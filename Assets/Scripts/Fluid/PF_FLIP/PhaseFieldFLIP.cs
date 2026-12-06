using Abecombe.GPUUtil;
using System.IO;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;

public class PhaseFieldFLIP : MonoBehaviour
{
    private struct Particle
    {
        public uint2 Position;
        public uint2 Velocity;
    }

    public enum DrawType
    {
        Particles,
        Mesh,
    }

    public ComputeShader initCs;
    public ComputeShader buildLutCs;
    public ComputeShader splatP2GCs;
    public ComputeShader NBCs;
    public ComputeShader JFACs;
    public ComputeShader projectionCs;
    public ComputeShader G2PCs;
    public ComputeShader countingSortCs;
    
    public ComputeShader mcCs;
    public ComputeShader solverCs;
    // Level-0 packed smoother module (MGPCG_Packed.compute). Optional: when
    // packedLevel0 is on, this must be assigned; the choice is made once in
    // Start() and cannot be switched at runtime.
    public ComputeShader solverPackedCs;

    // A/B: bit-reverse the P2G source-cell order inside each block so a warp's
    // shared atomics spread over the tile instead of colliding on neighbours.
    public bool permuteScatterCells = true;

    [Range(0, 1)]
    public float flipness;
    // air's kinematic viscosity is ~15x water's — air eddies should
    // dissipate faster, so G2P blends more PIC into air particles.
    // `flipness` stays the water side (keeps its serialized value)
    [Range(0, 1)]
    public float airFlipness = 0.9f;

    // Ballistic spray is pure free fall; blend a little ambient air velocity
    // into it each frame so droplets are dragged by the wind.
    [Range(0, 1)]
    public float sprayAirMix = 0.05f;
    [Range(0f, 5f)] 
    public float mouseForce = 1;
    [Range(0f, 5f)] 
    public float mouseForceRange = 2;
    
    [Range(0, 2)]
    public float threshold = 0.5f;

    public DrawType drawType;

    public Material meshMat;
    public Material digitMat;
    
    private Material _material;
    
    private readonly GPUDoubleBuffer<Particle> _particles = new();
    private readonly GPUBuffer<float4> _particleRendering = new();
    
    private readonly GPUDoubleBuffer<uint> _particleID = new();
    private readonly GPUDoubleBuffer<uint> _particleHash = new();
    // End-only per-cell ranges (one uint per cell; begin = previous end).
    private readonly GPUDoubleBuffer<uint> _gridParticleRange = new();
    private readonly GPUBuffer<uint2> _blockParticleRange = new();
    
    private readonly GPUBuffer<uint> _scanFlags = new();
    private readonly GPUBuffer<int> _gridWeightsTemp = new();
    
    private readonly GPUTexture3D _gridTypes = new();
    private readonly GPUTexture3D _gridVelocity = new();
    private readonly GPUTexture3D _gridOldVelocity = new();
    private readonly GPUTexture3D[] _gridCoefficientPymaid = new GPUTexture3D[MGLevel];
    private readonly GPUTexture3D[] _gridDivergencePymaid = new GPUTexture3D[MGLevel];
    private readonly GPUTexture3D[] _gridPressurePymaid = new GPUTexture3D[MGLevel];
    private readonly GPUTexture3D _gridLaplace = new();
    private readonly GPUTexture3D _gridP = new();
    // PCG state, all full-res: z = M^-1 r (the V-cycle's fine-level working
    // field), r = b - A x, and the second half of the direction ping-pong
    // (the direction is never updated in place: Laplace/Dot/UpdateVR read it
    // while UpdateP writes the other buffer).
    private readonly GPUTexture3D _gridZ = new();
    private readonly GPUTexture3D _gridResidual = new();
    private readonly GPUTexture3D _gridPAux = new();
    private readonly GPUTexture3D _gridSDF = new();
    // two-phase: low 8 bits = water particle count, bit 8 = water-cell flag
    private readonly GPUTexture3D _gridPhase = new();
    
    private readonly GPUDoubleTexture3D _gridSeed = new();

    private ComputeBuffer _argsBuffer;
    private ComputeBuffer _verticesBuffer;
    
    private ComputeBuffer _dotBuffer;
    private ComputeBuffer _dotPartials;
    private ComputeBuffer _solverDiag;
    private ComputeBuffer _counterBuffer;

    // Level-0 packed red/black smoother state. Pressure holds four
    // same-color cells per float4 word; coefficients hold four SoA planes
    // (diagonal, -x, -y, -z) per color. See the packed kernels in
    // MGPCG.compute.
    // Reference-style split: pressure uses two buffers (own = UAV, opposite
    // = SRV); RHS and coefficients use one buffer with red/black halves.
    private ComputeBuffer _packedRedP;
    private ComputeBuffer _packedBlackP;
    private ComputeBuffer _packedB;
    private ComputeBuffer _packedC;
    private ComputeShader _packedCs;
    private bool _usePackedLevel0;
    private int PackedWordCount => NumGrids / 8;

    // PCG iterations per frame. Each one costs a full V-cycle (the
    // preconditioner) plus one Laplace + two dots, so this is the main
    // solver-side knob.
    [Range(1, 32)]
    public int pcgIterations = 4;

    // The solver writes one (rz, pAp, alpha, beta) record per iteration into
    // _solverDiag; size the buffer for this cap and clamp the loops to it
    // (the serialized value can exceed the old Range).
    private const int MaxPcgIterations = 32;
    private int PcgIterations => Mathf.Clamp(pcgIterations, 1, MaxPcgIterations);

    // μ-cycle: 1 = V-cycle, 2 = W-cycle, 3 = F-cycle. A larger μ spends more
    // coarse-level work (cheap in traffic, levels shrink 8x) to strengthen
    // the preconditioner for high-density-contrast operators.
    [Range(1, 3)]
    public int cycleMu = 1;

    // Red-black GS relaxation factor: 1.0 = plain GS, >1 over-relaxed.
    // High density contrast tends to dislike the previous 1.2.
    [Range(0.5f, 1.5f)]
    public float smootherOmega = 1.0f;

    // Safety clamp on the grid velocity after AddForce (0 = unlimited).
    // The air phase amplifies pressure errors by the face mobility (~1000),
    // so one failed solve can otherwise turn into an unrecoverable blow-up.
    [Range(0f, 500f)]
    public float maxVelocity = 50f;

    // NOTE: do not project the air/water region means out of the residual.
    // Those constants are only NEAR-null (weakly coupled across the diffuse
    // interface), not null; the air-minus-water constant is the pressure jump
    // holding the free surface up, so projecting it makes CG "converge" while
    // the liquid falls freely. Only the global constant (the true nullspace
    // of the all-Neumann operator) is projected.

    // A/B switch: level-0 V-cycle smoothing through the packed red/black
    // buffers instead of the interleaved pressure texture. Read once in
    // Start(); changing it at runtime has no effect.
    public bool packedLevel0 = true;

    // Logs the CG scalars once per frame (async readback of _dotBuffer):
    // slot 0/2 are r.z, slot 1 is p.Ap. |r.z| should shrink every iteration.
    public bool debugSolverDots;

    // Crash capture: after each frame's pressure iterations the true residual
    // ||b - A p||_2 is read back (slot 3 of _dotBuffer). If it exceeds the
    // threshold, the simulation is paused and every coefficient level plus
    // the level-0 RHS/solution is written to <project>/CrashDumps/<stamp>/,
    // so the failing solve can be replayed offline without re-simulating.
    public bool captureCrash = true;
    public float crashResidualThreshold = 1e2f;
    private float _lastResidual;
    private bool _crashDumped;
    // [0] = ||b - A p||^2, [1] = ||b||^2
    private readonly float[] _residualReadback = new float[2];

    // Adaptive solve budget: the previous frame's final residual and ||b|| are
    // read back with the crash-capture slot, and decide how many CG iterations
    // this frame gets. A rest-state frame is already at solver noise with a
    // handful of iterations, so it shrinks to minPcgIterations; a frame that
    // did not converge goes straight back to the full PcgIterations.
    public bool adaptiveSolve = true;
    [Min(1)] public int minPcgIterations = 4;
    [Tooltip("Absolute true residual below which a frame counts as converged.")]
    public float earlyStopResidual = 0.1f;
    [Tooltip("Relative residual |r|/|b| below which a frame counts as converged.")]
    public float convergedRelativeResidual = 1e-2f;
    private int _nextPcgIterations;
    private int _lastIterations;
    private float _lastRelativeResidual;
    
    // Band budget: particles live ONLY around the water-air interface —
    // solid interfaces carry no band. After the dam breaks the pool
    // surface spans the floor (~33K cells * 6 layers * 8 ~ 1.6M) and
    // splashes grow it transiently; 128 layers is comfortable headroom.
    private const int ParticlesBufferSize = 256 * 128 * 200;
    private const float InitScale = 0.7f;
    // Reduced for the crash-capture reproduction loop (was 256x128x128).
    private static readonly int3 GridSize = new int3(128, 128, 128);
    private const float GridSpacing = 0.2f;
    private int NumGrids => GridSize.x * GridSize.y * GridSize.z;

    private int _kernelInitParticles;
    private int _kernelInitSDF;
    private int _kernelParticlesCounterInit;

    private int _kernelClearGrid;
    private int _kernelCounting;
    private int _kernelClearScanFlagsSort;
    private int _kernelScanRange;
    private int _kernelRearrange;

    private int _kernelClassifyPhase;
    private int _kernelSetGridType;
    private int _kernelSetGridLevel;
    private int _kernelClearScanFlags;
    private int _kernelParticlesCounter;
    private int _kernelResampleParticles;
    
    private int _kernelInitSeeds;
    private int _kernelJFA6Pass;
    private int _kernelFinalDistance;
    
    private int _kernelBlockRange;
    private int _kernelClearGridWeight;
    private int _kernelSplatP2GBucket;
    private int _kernelSplatP2GDensityBucket;
    private int _kernelNormalize;
    private int _kernelSplatForce;

    private int _kernelDivergence;
    private int _kernelUpdateVelocity;
    private int _kernelG2P;
    private int _kernelAdvectionBlock;
    private int _kernelGridAdvection;

    private int _kernelRendering;

    // MGPCG.compute kernels (found by name: the PCG path reorders them)
    private int _kernelSmoothRed;
    private int _kernelSmoothBlack;
    private int _kernelRestrict;
    private int _kernelProlongate;
    private int _kernelSymmetricSmooth;
    private int _kernelDot;
    private int _kernelDotFinal;
    private int _kernelLaplace;
    private int _kernelUpdateVR;
    private int _kernelUpdateP;
    private int _kernelResidual;
    private int _kernelResidualSum;
    private int _kernelProjectResidual;

    // Level-0 packed red/black smoother
    private int _kernelPackedClearPressure;
    private int _kernelPackedPackPressure;
    private int _kernelPackedPackRhs;
    private int _kernelPackedUnpackPressure;
    private int _kernelPackedPackCoefficients;
    private int _kernelPackedSmoothRed;
    private int _kernelPackedSmoothBlack;
    
    private const int _pGroupThreadsX = ((ParticlesBufferSize) + 127) / 128;
    // Every GROUP_THREADS_D3 kernel dispatched with _gGroupThreads here
    // (Normalize / AddForce in SplatParticleToGrid, Divergence /
    // UpdateVelocity in PressureProjection) includes NBFlipUtils.hlsl, i.e.
    // [numthreads(8,8,8)] — (GridSize+7)/8 covers the domain exactly once.
    // Do NOT widen these dispatches: UpdateVelocity is an in-place
    // read-modify-write of _VelocityW, so over-dispatch is a data race that
    // applies the pressure gradient several times per cell and kills flow.
    private readonly int3 _gGroupThreads = (GridSize + new int3(7, 7, 7)) / new int3(8, 8, 8);
    
    private MaterialPropertyBlock _mpb;
    private float ParticleRadius => GridSpacing * 0.5f;
    
    private ComputeBuffer _particleRenderingBufferWithArgs;
    private Camera _cam;
    private OrbitCamera _orbitCamera;
    private float2 _lastMousePlane = float2.zero;
    
    private int[] _particlesCount = new int[1];

    private int _vertBufferSize;
    private Bounds _bounds;
    private bool _slowDown;
    private bool _pause;

    private const int MGLevel = 5;
    
    void Start()
    {
        _cam = Camera.main;
        _orbitCamera = _cam.GetComponent<OrbitCamera>();
        
        _particles.Init(ParticlesBufferSize);
        _particleRendering.Init(ParticlesBufferSize);
        _particleID.Init(ParticlesBufferSize);
        _particleHash.Init(ParticlesBufferSize);
        
        _gridParticleRange.Init(NumGrids);
        _blockParticleRange.Init(NumGrids / 512);
        _scanFlags.Init(DivRoundUp(NumGrids, 512) + 2);
        _gridVelocity.Init(GridSize, RenderTextureFormat.ARGBHalf);
        _gridOldVelocity.Init(GridSize, RenderTextureFormat.ARGBHalf);
        _gridTypes.Init(GridSize, RenderTextureFormat.RInt);
        // The whole CG working set is full float. CG multiplies its inputs'
        // relative error into the scalars every iteration: with half (5e-4)
        // the preconditioned residual stops decreasing once it is ~1e-3 of
        // its initial value, beta exceeds 1, and alpha runs away (a
        // 32^3 reproduction with 5e-4 perturbations shows alpha 1 -> 493 ->
        // 1577 and |r| growing again). The pressure itself stays half: it is
        // only the output of the solve and is not read back inside CG.
        _gridLaplace.Init(GridSize, RenderTextureFormat.RFloat);   // A p
        _gridP.Init(GridSize, RenderTextureFormat.RFloat);         // direction
        _gridZ.Init(GridSize, RenderTextureFormat.RFloat);         // M^-1 r (V-cycle level 0)
        _gridResidual.Init(GridSize, RenderTextureFormat.RFloat);  // b - A x
        _gridPAux.Init(GridSize, RenderTextureFormat.RFloat);      // direction ping-pong
        _gridSDF.Init(GridSize, RenderTextureFormat.RHalf);
        _gridPhase.Init(GridSize, RenderTextureFormat.RInt);
        _gridSeed.Init(GridSize, RenderTextureFormat.RInt);
        
        for (int i = 0; i < MGLevel; i++)
        {
            // Pressure and divergence are full float: V is accumulated over
            // the CG iterations, and PF's velocity update multiplies pressure
            // errors by the face mobility (up to 1000 in air). Half V noise
            // there is amplified ~1000x and was the main explosion source.
            _gridPressurePymaid[i] = new GPUTexture3D();
            _gridPressurePymaid[i].Init(GridSize >> i, RenderTextureFormat.RFloat);
            _gridDivergencePymaid[i] = new GPUTexture3D();
            _gridDivergencePymaid[i].Init(GridSize >> i, RenderTextureFormat.RFloat);
            // Coefficients stay half: face mobilities (1, 2, 1000) are exact
            // in fp16; only the summed diagonal rounds.
            _gridCoefficientPymaid[i] = new GPUTexture3D();
            _gridCoefficientPymaid[i].Init(GridSize >> i, RenderTextureFormat.ARGBHalf);
        }
        
        _gridWeightsTemp.Init(NumGrids * 7);
        // 0/2: rz ping-pong, 1: pAp, 3: residual sum for mean projection,
        // 4: ||b||^2 — floats (see MGPCG.compute)
        _dotBuffer = new ComputeBuffer(8, sizeof(float));
        // per-iteration (rz, pAp, alpha, beta) records for debugSolverDots
        _solverDiag = new ComputeBuffer(4 * MaxPcgIterations, sizeof(float));
        // one partial per Dot dispatch group, reduced by DotFinal
        _dotPartials = new ComputeBuffer(
            (GridSize.x / 8) * (GridSize.y / 8) * (GridSize.z / 8), sizeof(float));
        _counterBuffer = new ComputeBuffer(1, sizeof(uint));
        _counterBuffer.SetData(new uint[] { 0 });

        // Level-0 packed smoother is chosen once here; runtime toggles are
        // ignored. The module lives in a separate compute shader.
        _usePackedLevel0 = packedLevel0 && solverPackedCs != null;
        if (packedLevel0 && solverPackedCs == null)
            Debug.LogWarning("packedLevel0 is enabled but solverPackedCs is not assigned; using the classic level-0 smoother.");
        if (_usePackedLevel0)
            Debug.Log("PF_FLIP: level-0 packed red/black smoother enabled.");
        if (_usePackedLevel0)
        {
            _packedCs = solverPackedCs;
            // Pressure: two buffers. RHS: one buffer, halves. Coefficients:
            // one buffer, halves, four planes per color.
            // Every word is 4 x fp16 = one uint2 (8 bytes).
            _packedRedP = new ComputeBuffer(PackedWordCount, 8);
            _packedBlackP = new ComputeBuffer(PackedWordCount, 8);
            _packedB = new ComputeBuffer(PackedWordCount * 2, 8);
            _packedC = new ComputeBuffer(PackedWordCount * 8, 8);
        }

        _kernelInitParticles = initCs.FindKernel("InitParticles");
        _kernelInitSDF = initCs.FindKernel("InitLevel");
        _kernelParticlesCounterInit = initCs.FindKernel("ParticlesCounter");

        _kernelClearGrid = countingSortCs.FindKernel("ClearGrid");
        _kernelCounting = countingSortCs.FindKernel("Counting");
        _kernelClearScanFlagsSort = countingSortCs.FindKernel("ClearScanFlags");
        _kernelScanRange = countingSortCs.FindKernel("ScanRange");
        _kernelRearrange = countingSortCs.FindKernel("Rearrange");
        
        _kernelBlockRange = splatP2GCs.FindKernel("BlockRange");
        _kernelClearGridWeight = splatP2GCs.FindKernel("ClearGridWeight");
        _kernelSplatP2GBucket = splatP2GCs.FindKernel("P2GBucket");
        _kernelSplatP2GDensityBucket = splatP2GCs.FindKernel("P2GDensityBucket");
        _kernelNormalize = splatP2GCs.FindKernel("Normalize");
        _kernelSplatForce = splatP2GCs.FindKernel("AddForce");

        _kernelClassifyPhase = NBCs.FindKernel("ClassifyGridPhase");
        _kernelSetGridType = NBCs.FindKernel("SetGridType");
        _kernelSetGridLevel = NBCs.FindKernel("SetGridLevel");
        _kernelParticlesCounter = NBCs.FindKernel("ParticlesCounter");
        _kernelClearScanFlags = NBCs.FindKernel("ClearScanFlags");
        _kernelResampleParticles = NBCs.FindKernel("ResampleParticles");
        
        _kernelInitSeeds = JFACs.FindKernel("InitSeeds");
        _kernelJFA6Pass = JFACs.FindKernel("JFA6Pass");
        _kernelFinalDistance = JFACs.FindKernel("FinalDistance");
        
        _kernelDivergence = projectionCs.FindKernel("CalcDivergence");
        _kernelUpdateVelocity = projectionCs.FindKernel("UpdateVelocity");
        
        _kernelG2P = G2PCs.FindKernel("G2P");
        _kernelAdvectionBlock = G2PCs.FindKernel("AdvectionBlock");
        _kernelGridAdvection = G2PCs.FindKernel("GridAdvection");
        _kernelRendering = initCs.FindKernel("PrepareForRendering");

        _kernelSmoothRed = solverCs.FindKernel("SmoothRed");
        _kernelSmoothBlack = solverCs.FindKernel("SmoothBlack");
        _kernelRestrict = solverCs.FindKernel("Restrict");
        _kernelProlongate = solverCs.FindKernel("Prolongate");
        _kernelSymmetricSmooth = solverCs.FindKernel("SymmetricSmooth");
        _kernelDot = solverCs.FindKernel("Dot");
        _kernelDotFinal = solverCs.FindKernel("DotFinal");
        _kernelLaplace = solverCs.FindKernel("Laplace");
        _kernelUpdateVR = solverCs.FindKernel("UpdateVR");
        _kernelUpdateP = solverCs.FindKernel("UpdateP");
        _kernelResidual = solverCs.FindKernel("Residual");
        _kernelResidualSum = solverCs.FindKernel("ResidualSum");
        _kernelProjectResidual = solverCs.FindKernel("ProjectResidual");

        if (_usePackedLevel0)
        {
            _kernelPackedClearPressure = _packedCs.FindKernel("PackedClearPressure");
            _kernelPackedPackPressure = _packedCs.FindKernel("PackedPackPressure");
            _kernelPackedPackRhs = _packedCs.FindKernel("PackedPackRhs");
            _kernelPackedUnpackPressure = _packedCs.FindKernel("PackedUnpackPressure");
            _kernelPackedPackCoefficients = _packedCs.FindKernel("PackedPackCoefficients");
            _kernelPackedSmoothRed = _packedCs.FindKernel("SmoothPackedRed");
            _kernelPackedSmoothBlack = _packedCs.FindKernel("SmoothPackedBlack");
        }

        // UnityEditorInternal.RenderDoc.BeginCaptureRenderDoc(EditorWindow.focusedWindow);
        InitParticles();
        // UnityEditorInternal.RenderDoc.EndCaptureRenderDoc(EditorWindow.focusedWindow);
        
        
        _particleRenderingBufferWithArgs = new ComputeBuffer(1, 5*sizeof(uint), ComputeBufferType.IndirectArguments);
        var args = new uint[5];
        args[0] = (uint)_particlesCount[0];
        args[1] = 1;
        _particleRenderingBufferWithArgs.SetData(args);
        
        _mpb = new MaterialPropertyBlock();
        
        _mpb.SetBuffer("_ParticleRenderingBuffer", _particleRendering);
        _mpb.SetFloat("_Radius", ParticleRadius);
        _mpb.SetFloat("_NearClipPlane", Camera.main.nearClipPlane);
        _mpb.SetFloat("_FarClipPlane", Camera.main.farClipPlane);
        _mpb.SetVector("_SlowColor", new Color(0.02f, 0.124f, 0.375f, 1f));
        _mpb.SetVector("_FastColor", new Color(0.5999911f, 0.7552593f, 0.9150943f, 1f));
        _mpb.SetVector("_VelocityRange", new Vector2(2f, 8f));
        _mpb.SetFloat("_FresnelPower", 0.3f);
        
        // PF_FLIP copy of ParticleInstance: decodes the phase from the w
        // sign and draws air particles at half radius. GPU_FLIP/NB_FLIP
        // keep using ParticleRendering/ParticleInstance untouched.
        _material = new Material(Shader.Find("ParticleRendering/ParticleInstanceTwoPhase"));

        float3 size = (float3)GridSize * GridSpacing;
        _vertBufferSize = Mathf.RoundToInt(Mathf.Pow(GridSize.x, 2.6f)) * 3;
        _verticesBuffer = new ComputeBuffer(_vertBufferSize, sizeof(float) * 4);
        meshMat.SetBuffer("_Buffer", _verticesBuffer);
        meshMat.SetVector("_Size", new Vector4(size.x, size.y, size.z));
        meshMat.SetTexture("_Density", _gridVelocity);

        _argsBuffer = new ComputeBuffer(5, sizeof(uint), ComputeBufferType.IndirectArguments);
        _argsBuffer.SetData(new[] {0, 1, 0, 0, 0});

        _bounds = new Bounds(size * 0.5f, size);

        _labelStyle = new GUIStyle()
        {
            alignment = TextAnchor.UpperLeft,
            fontSize = 32,
            normal = { textColor = Color.white }
        };
        
        digitMat.SetBuffer("_Counter", _counterBuffer);
        
        _nextPcgIterations = PcgIterations;
        _lastIterations = PcgIterations;

        Debug.Log($"Initializing GPU flip with particles: {ParticlesBufferSize}, GridSize: {GridSize}, numCells: {NumGrids}, bufferSize: {_vertBufferSize}");
        Debug.Log($"Initializing GPU flip with particlesT: {_pGroupThreadsX}, GridSizeT: {_gGroupThreads}");
    }

    // Update is called once per frame
    void Update()
    {
        if (Input.GetKeyUp(KeyCode.Space))
            _slowDown = !_slowDown;
        if (Input.GetKeyUp(KeyCode.P))
            _pause = !_pause;
        // if (Time.frameCount < 3)
        Simulation();
        
        if (drawType == DrawType.Mesh)
            Graphics.DrawProceduralIndirect(meshMat, _bounds, MeshTopology.Triangles, _argsBuffer);
        else
            Graphics.DrawProceduralIndirect(_material,
                _bounds,
                MeshTopology.Points,
                _particleRenderingBufferWithArgs,
                0,
                null,
                _mpb,
                ShadowCastingMode.Off,
                false
            );
        
    }

    private void LateUpdate()
    {
        digitMat.SetBuffer("_Counter", _counterBuffer);
        Graphics.DrawProcedural(digitMat, new Bounds(Vector3.zero, Vector3.one), MeshTopology.Quads, 4);
    }

    private void OnDrawGizmos()
    {
        Gizmos.color = Color.green;
        Gizmos.DrawWireCube(_bounds.center, _bounds.size);
    }

    private GUIStyle _labelStyle;

    private void OnGUI()
    {
        GUI.Label(new Rect(10, 10, 300, 20),
            $"Particles: {_particlesCount[0]} / {ParticlesBufferSize}", _labelStyle);
        if (captureCrash)
            GUI.Label(new Rect(10, 32, 520, 20),
                $"Pressure residual: {_lastResidual:E3} (|r|/|b| {_lastRelativeResidual:E2})  " +
                $"iters={_lastIterations}{(adaptiveSolve ? "/" + PcgIterations : "")}  " +
                $"(stop at {crashResidualThreshold:E1})",
                _labelStyle);
    }

    private void Simulation()
    {
        // if (Time.frameCount > 20) return;
        // _counterBuffer.GetData(_particlesCount);
        // Debug.Log($"Particles: {_particlesCount[0]} / {ParticlesBufferSize}");
        // if (_particlesCount[0] <= 0 || _particlesCount[0] >= ParticlesBufferSize) return;
        // if (Time.frameCount == 10)
        // UnityEditorInternal.RenderDoc.BeginCaptureRenderDoc(EditorWindow.focusedWindow);
        var cmd = CommandBufferPool.Get("FLIP");
        cmd.Clear();
        
        if (!_pause)
        {
            cmd.BeginSample("BuildLUT");
            BuildLut(cmd);
            cmd.EndSample("BuildLUT");
            
            cmd.BeginSample("Resample");
            ResampleParticles(cmd);
            cmd.EndSample("Resample");
            
            cmd.BeginSample("P2G");
            ParticleToGrid(cmd);
            cmd.EndSample("P2G");
            
            cmd.BeginSample("Projection");
            Projection(cmd);
            cmd.EndSample("Projection");
            
            cmd.BeginSample("G2P");
            GridToParticle(cmd);
            cmd.EndSample("G2P");
        }
        
        cmd.BeginSample("Rendering");
        if (drawType == DrawType.Mesh)
            PrepareForRenderingMesh(cmd);
        else
            PrepareForRenderParticles(cmd);
        cmd.EndSample("Rendering");
        
        Graphics.ExecuteCommandBuffer(cmd);
        cmd.Clear();
        CommandBufferPool.Release(cmd);

        if (!_pause && (captureCrash || adaptiveSolve))
            ReadSolverStats();

        if (debugSolverDots)
            AsyncGPUReadback.Request(_solverDiag, request =>
            {
                if (request.hasError) return;
                var d = request.GetData<float>();
                // One record per CG step: rz is r.z (must shrink every
                // iteration), pAp is p.Ap (must stay negative for this
                // negative-definite operator), beta = rz'/rz (must stay < 1).
                var sb = new System.Text.StringBuilder("PCG");
                for (int i = 0; i < _lastIterations; i++)
                {
                    int b = i * 4;
                    sb.Append($"\n  it{i}: rz={d[b]:E3} pAp={d[b + 1]:E3} " +
                              $"alpha={d[b + 2]:F4} beta={d[b + 3]:F4}");
                }
                Debug.Log(sb.ToString());
            });
        // if (Time.frameCount == 10)
        // UnityEditorInternal.RenderDoc.EndCaptureRenderDoc(EditorWindow.focusedWindow);
    }

    // Fires once per frame after the pressure iterations and reads back
    // ||b - A p||^2 (slot 3) and ||b||^2 (slot 4). The ratio drives the
    // adaptive iteration budget; an absolute blow-up pauses the sim and dumps
    // the linear system for offline replay.
    private void ReadSolverStats()
    {
        // Blocking read of two floats: at the reduced test size the stall is
        // small, and it guarantees the numbers match the frame that just ran.
        _dotBuffer.GetData(_residualReadback, 0, 3, 2);
        float r2 = Mathf.Max(0f, _residualReadback[0]);
        float b2 = Mathf.Max(0f, _residualReadback[1]);
        _lastResidual = Mathf.Sqrt(r2);
        _lastRelativeResidual = b2 > 1e-12f ? _lastResidual / Mathf.Sqrt(b2) : 0f;

        if (adaptiveSolve)
        {
            bool converged = b2 <= 1e-12f
                || _lastResidual <= earlyStopResidual
                || _lastRelativeResidual <= convergedRelativeResidual;
            _nextPcgIterations = converged
                ? Mathf.Max(minPcgIterations, _nextPcgIterations / 2)
                : PcgIterations;
        }

        if (!captureCrash || _crashDumped) return;
        if (_lastResidual <= crashResidualThreshold) return;

        _crashDumped = true;
        _pause = true;

        string projectRoot = Path.GetFullPath(Path.Combine(Application.dataPath, ".."));
        string dumpDir = Path.Combine(projectRoot, "CrashDumps",
            $"{System.DateTime.Now:yyyyMMdd_HHmmss}_f{Time.frameCount}");
        Directory.CreateDirectory(dumpDir);

        for (int level = 0; level < MGLevel; level++)
        {
            int3 n = GridSize >> level;
            DumpTexture(_gridCoefficientPymaid[level].Data,
                Path.Combine(dumpDir, $"coeff_L{level}_{n.x}x{n.y}x{n.z}_half4.bin"));
        }
        int3 m = GridSize;
        DumpTexture(_gridDivergencePymaid[0].Data,
            Path.Combine(dumpDir, $"divergence_L0_{m.x}x{m.y}x{m.z}_float.bin"));
        DumpTexture(_gridPressurePymaid[0].Data,
            Path.Combine(dumpDir, $"pressure_L0_{m.x}x{m.y}x{m.z}_float.bin"));

        File.WriteAllLines(Path.Combine(dumpDir, "manifest.txt"), new[]
        {
            $"frame {Time.frameCount}",
            $"grid {GridSize.x} {GridSize.y} {GridSize.z}",
            $"spacing {GridSpacing}",
            $"levels {MGLevel}",
            $"pcgIterations {PcgIterations}",
            $"cycleMu {cycleMu}",
            $"smootherOmega {smootherOmega}",
            $"packedLevel0 {_usePackedLevel0}",
            $"residualL2 {_lastResidual:R}",
            $"relativeResidual {_lastRelativeResidual:R}",
            $"iterations {_lastIterations}",
            $"threshold {crashResidualThreshold:R}",
            "layout: x fastest, then y, then z",
            "coeff channels: (diagonal, -x, -y, -z) face coefficients, fp16",
            "divergence/pressure: fp32",
        });
        Debug.Log($"[PF_FLIP] residual {_lastResidual:E3} > {crashResidualThreshold:E3}: " +
                  $"paused and dumped the linear system to {dumpDir}");
    }

    private static void DumpTexture(Texture src, string path)
    {
        int w = src.width;
        int h = src.height;
        // The plain Request(Texture) overload only returns the first depth
        // slice of a Texture3D (128*128*8 bytes for a 128^3 ARGBHalf), so
        // fetch the volume slice by slice and concatenate.
        int depth = src is RenderTexture rt ? Mathf.Max(1, rt.volumeDepth) : 1;
        using (var stream = new FileStream(path, FileMode.Create, FileAccess.Write))
        {
            for (int z = 0; z < depth; z++)
            {
                var request = AsyncGPUReadback.Request(src, 0, 0, w, 0, h, z, 1);
                request.WaitForCompletion();
                if (request.hasError)
                {
                    Debug.LogError($"[PF_FLIP] readback failed: {path} (slice {z})");
                    return;
                }
                byte[] bytes = request.GetData<byte>().ToArray();
                stream.Write(bytes, 0, bytes.Length);
            }
        }
        Debug.Log($"[PF_FLIP] dumped {path} ({new FileInfo(path).Length} bytes)");
    }

    private void InitParticles()
    {
        initCs.SetFloat("_Scale", InitScale);
        initCs.SetFloat("_CellSize", GridSpacing);
        initCs.SetFloat("_InvCellSize", 1f / GridSpacing);
        initCs.SetInt("_NumParticles", ParticlesBufferSize);

        // Init blocks align with the InitLevel half-space split along y:
        // bottom half water, top half air (gravity-stable start). Block 0
        // (water) sits at the floor, block 1 (air) at the ceiling, both
        // centered in x/z. The init counter + spawner rebuilds band
        // particles from _GridPhase anyway; these blocks are a semantic
        // fallback — and at the current pool size the Morton cube is
        // taller than the 12.8-unit half-height, so they straddle the
        // interface. Harmless: they are never read (the init counter
        // emits -1 IDs across the whole band and ResampleParticles
        // re-spawns from _GridPhase).
        int fillEdge = Mathf.CeilToInt(Mathf.Pow(ParticlesBufferSize / 2f, 1f / 3f));
        float blockExtent = fillEdge * GridSpacing * InitScale;
        float3 domain = (float3)GridSize * GridSpacing;
        float lo = GridSpacing;
        float xz = (domain.x - blockExtent) * 0.5f;
        float3 bottomCorner = new float3(xz, lo, (domain.z - blockExtent) * 0.5f);
        float3 topCorner = new float3(xz, domain.y - lo - blockExtent, (domain.z - blockExtent) * 0.5f);
        initCs.SetVector("_InitMin0", new float4(bottomCorner, 1));
        initCs.SetVector("_InitMin1", new float4(topCorner, 1));
        initCs.SetVector("_GridSize", new Vector4(GridSize.x, GridSize.y, GridSize.z, 1));
        initCs.SetBuffer(_kernelInitParticles, "_ParticlesW", _particles.Read);
        initCs.SetBuffer(_kernelInitParticles, "_ParticlesIDW", _particleID.Read);
        initCs.Dispatch(_kernelInitParticles, ParticlesBufferSize / 128, 1, 1);
        
        var cmd = CommandBufferPool.Get("FLIP");
        cmd.Clear();
        
        SetParams(cmd, initCs);

        cmd.SetComputeTextureParam(initCs, _kernelInitSDF, "_GridSDFW", _gridSDF);
        cmd.SetComputeTextureParam(initCs, _kernelInitSDF, "_GridPhaseW", _gridPhase);
        cmd.DispatchCompute(initCs, _kernelInitSDF, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);
        
        var cs = JFACs;
        SetParams(cmd, cs);
        int kernel = _kernelInitSeeds;
        cmd.SetComputeTextureParam(cs, kernel, "_GridSDFR", _gridSDF);
        cmd.SetComputeTextureParam(cs, kernel, "_SeedBufferW", _gridSeed.Read);
        cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);
        
        kernel = _kernelJFA6Pass;
        int stepSize = 8;
        while(stepSize > 0)
        {
            cmd.SetComputeIntParam(cs, "_StepSize", stepSize);
            cmd.SetComputeTextureParam(cs, kernel, "_SeedBufferR", _gridSeed.Read);
            cmd.SetComputeTextureParam(cs, kernel, "_SeedBufferW", _gridSeed.Write);
            cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);
            _gridSeed.Swap();
            stepSize >>= 1;
        }

        kernel = _kernelFinalDistance;
        cmd.SetComputeTextureParam(cs, kernel, "_SeedBufferR", _gridSeed.Read);
        cmd.SetComputeTextureParam(cs, kernel, "_GridSDFW", _gridSDF);
        cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);
        
        cs = NBCs;
        SetParams(cmd, cs);
        
        kernel = _kernelClearScanFlags;
        cmd.SetComputeBufferParam(cs, kernel, "_CounterW", _counterBuffer);
        cmd.SetComputeBufferParam(cs, kernel, "_PartitionScanDescriptors", _scanFlags);
        cmd.DispatchCompute(cs, kernel, DivRoundUp(NumGrids / 512 + 2, 128), 1, 1);

        kernel = _kernelParticlesCounterInit;
        cmd.SetComputeTextureParam(initCs, kernel, "_GridSDFR", _gridSDF);
        cmd.SetComputeBufferParam(initCs, kernel, "_PartitionScanDescriptors", _scanFlags);
        cmd.SetComputeBufferParam(initCs, kernel, "_CounterW", _counterBuffer);
        cmd.SetComputeBufferParam(initCs, kernel, "_ParticlesIDW", _particleID.Read);
        cmd.SetComputeBufferParam(initCs, kernel, "_ParticlesRangeW", _gridParticleRange.Write);
        cmd.DispatchCompute(initCs, kernel, DivRoundUp(NumGrids, 512), 1, 1);
        
        _gridParticleRange.Swap();
        
        kernel = _kernelResampleParticles;;
        cmd.SetComputeTextureParam(cs, kernel, "_VelocityR", _gridVelocity);
        cmd.SetComputeTextureParam(cs, kernel, "_GridPhaseR", _gridPhase);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesRangeR", _gridParticleRange.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesIDR", _particleID.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesR", _particles.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesW", _particles.Write);
        cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);

        _particles.Swap();

        kernel = _kernelSetGridType;
        cmd.SetComputeTextureParam(cs, kernel, "_GridSDFR", _gridSDF);
        cmd.SetComputeTextureParam(cs, kernel, "_GridPhaseR", _gridPhase);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesRangeR", _gridParticleRange.Read);
        cmd.SetComputeTextureParam(cs, kernel, "_GridTypesW", _gridTypes);
        cmd.SetComputeTextureParam(cs, kernel, "_GridCoefficientW", _gridCoefficientPymaid[0]);
        cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);
        
        Graphics.ExecuteCommandBuffer(cmd);
        cmd.Clear();
        CommandBufferPool.Release(cmd);
        
        _counterBuffer.GetData(_particlesCount);
        Debug.Log( "Init with particles count: " + _particlesCount[0]);
    }

    private void BuildLut(CommandBuffer cmd)
    {
        var cs = countingSortCs;
        SetParams(cmd, cs);

        // clear grid data
        int kernel = _kernelClearGrid;
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesRangeW", _gridParticleRange.Read);
        cmd.SetComputeTextureParam(cs, kernel, "_PressureW", _gridPressurePymaid[0]);
        cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);

        // clear scan flags
        kernel = _kernelClearScanFlagsSort;
        cmd.SetComputeBufferParam(cs, kernel, "_PartitionScanDescriptors", _scanFlags);
        cmd.DispatchCompute(cs, kernel, DivRoundUp(NumGrids / 512 + 2, 128), 1, 1);

        // counting pass - rank particles (each thread handles 15 particles)
        int countingGroups = DivRoundUp(ParticlesBufferSize, 128 * 8);
        kernel = _kernelCounting;
        cmd.SetComputeBufferParam(cs, kernel, "_CounterR", _counterBuffer);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesR", _particles.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesRangeW", _gridParticleRange.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesHashW", _particleHash.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesIDW", _particleID.Write);
        cmd.DispatchCompute(cs, kernel, countingGroups, 1, 1);

        // scan ranges to compute start offsets
        kernel = _kernelScanRange;
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesRangeW", _gridParticleRange.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_PartitionScanDescriptors", _scanFlags);
        cmd.DispatchCompute(cs, kernel, DivRoundUp(NumGrids, 512), 1, 1);

        // rearrange particles (each thread handles 15 particles)
        kernel = _kernelRearrange;
        cmd.SetComputeBufferParam(cs, kernel, "_CounterR", _counterBuffer);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesIDR", _particleID.Write);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesHashR", _particleHash.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesRangeR", _gridParticleRange.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesR", _particles.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesW", _particles.Write);
        cmd.DispatchCompute(cs, kernel, countingGroups, 1, 1);
        _particles.Swap();
        _particleID.Swap();
    }

    private void ResampleParticles(CommandBuffer cmd)
    {
        var cs = NBCs;
        SetParams(cmd, cs);

        // Classify cell phases from the freshly sorted particles BEFORE
        // SetGridType consumes them: water count + inherited sign for empty
        // cells (two-phase port of ClassifyGridPhaseJob)
        int kernel = _kernelClassifyPhase;
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesRangeR", _gridParticleRange.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesR", _particles.Read);
        cmd.SetComputeTextureParam(cs, kernel, "_GridSDFR", _gridSDF);
        cmd.SetComputeTextureParam(cs, kernel, "_GridPhaseW", _gridPhase);
        cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);

        kernel = _kernelSetGridType;
        cmd.SetComputeTextureParam(cs, kernel, "_GridSDFR", _gridSDF);
        cmd.SetComputeTextureParam(cs, kernel, "_GridPhaseR", _gridPhase);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesRangeR", _gridParticleRange.Read);
        cmd.SetComputeTextureParam(cs, kernel, "_GridTypesW", _gridTypes);
        cmd.SetComputeTextureParam(cs, kernel, "_GridCoefficientW", _gridCoefficientPymaid[0]);
        cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);

        kernel = _kernelSetGridLevel;
        cmd.SetComputeTextureParam(cs, kernel, "_GridTypesR", _gridTypes);
        cmd.SetComputeTextureParam(cs, kernel, "_GridPhaseR", _gridPhase);
        cmd.SetComputeTextureParam(cs, kernel, "_GridSDFW", _gridSDF);
        cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);

        cs = JFACs;
        SetParams(cmd, cs);
        kernel = _kernelInitSeeds;
        cmd.SetComputeTextureParam(cs, kernel, "_GridSDFR", _gridSDF);
        cmd.SetComputeTextureParam(cs, kernel, "_SeedBufferW", _gridSeed.Read);
        cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);
        
        kernel = _kernelJFA6Pass;
        int stepSize = 8;
        while(stepSize > 0)
        {
            cmd.SetComputeIntParam(cs, "_StepSize", stepSize);
            cmd.SetComputeTextureParam(cs, kernel, "_SeedBufferR", _gridSeed.Read);
            cmd.SetComputeTextureParam(cs, kernel, "_SeedBufferW", _gridSeed.Write);
            cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);
            _gridSeed.Swap();
            stepSize >>= 1;
        }

        kernel = _kernelFinalDistance;
        cmd.SetComputeTextureParam(cs, kernel, "_SeedBufferR", _gridSeed.Read);
        cmd.SetComputeTextureParam(cs, kernel, "_GridSDFW", _gridSDF);
        cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);
        
        cs = NBCs;
        SetParams(cmd, cs);
        
        kernel = _kernelClearScanFlags;
        cmd.SetComputeBufferParam(cs, kernel, "_CounterW", _counterBuffer);
        cmd.SetComputeBufferParam(cs, kernel, "_PartitionScanDescriptors", _scanFlags);
        cmd.DispatchCompute(cs, kernel, DivRoundUp(NumGrids / 512 + 2, 128), 1, 1);

        kernel = _kernelParticlesCounter;

        cmd.SetComputeTextureParam(cs, kernel, "_GridSDFR", _gridSDF);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesRangeR", _gridParticleRange.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_PartitionScanDescriptors", _scanFlags);
        cmd.SetComputeBufferParam(cs, kernel, "_CounterW", _counterBuffer);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesIDW", _particleID.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesRangeW", _gridParticleRange.Write);
        cmd.DispatchCompute(cs, kernel, DivRoundUp(NumGrids, 512), 1, 1);
        _gridParticleRange.Swap();
        
        kernel = _kernelResampleParticles;
        cmd.SetComputeTextureParam(cs, kernel, "_VelocityR", _gridVelocity);
        cmd.SetComputeTextureParam(cs, kernel, "_GridPhaseR", _gridPhase);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesRangeR", _gridParticleRange.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesIDR", _particleID.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesR", _particles.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesW", _particles.Write);
        cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);

        _particles.Swap();
    }

    private void ParticleToGrid(CommandBuffer cmd)
    {
        var cs = splatP2GCs;
        SetParams(cmd, cs);
        cmd.SetComputeIntParam(cs, "_PermuteCells", permuteScatterCells ? 1 : 0);

        // build per-block particle ranges from the Morton per-cell ranges
        int kernel = _kernelBlockRange;
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesRangeR", _gridParticleRange.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_BlockParticleRangeW", _blockParticleRange);
        cmd.DispatchCompute(cs, kernel, _blockParticleRange.Size, 1, 1);

        // clear the fixed-point accumulator (NumCells * 7 ints)
        kernel = _kernelClearGridWeight;
        cmd.SetComputeBufferParam(cs, kernel, "_WeightsSumW", _gridWeightsTemp);
        cmd.DispatchCompute(cs, kernel, NumGrids / 256, 1, 1);

        // bucket-scatter into the velocity/weight tile, one group per 8x8x8 block
        kernel = _kernelSplatP2GBucket;
        cmd.SetComputeBufferParam(cs, kernel, "_BlockParticleRangeR", _blockParticleRange);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesRangeR", _gridParticleRange.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_Particles", _particles.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_WeightsSumW", _gridWeightsTemp);
        cmd.SetComputeTextureParam(cs, kernel, "_GridSDFR", _gridSDF);
        cmd.DispatchCompute(cs, kernel, GridSize.x / 8, GridSize.y / 8, GridSize.z / 8);

        // density goes through its own centred 3x3x3 tile (plane 6), so the
        // velocity tile can carry the staggered +2 tap and stay under 32 KiB
        kernel = _kernelSplatP2GDensityBucket;
        cmd.SetComputeBufferParam(cs, kernel, "_BlockParticleRangeR", _blockParticleRange);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesRangeR", _gridParticleRange.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_Particles", _particles.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_WeightsSumW", _gridWeightsTemp);
        cmd.SetComputeTextureParam(cs, kernel, "_GridSDFR", _gridSDF);
        cmd.DispatchCompute(cs, kernel, GridSize.x / 8, GridSize.y / 8, GridSize.z / 8);

        // normalize velocity by accumulated weight, write density
        kernel = _kernelNormalize;
        cmd.SetComputeBufferParam(cs, kernel, "_WeightsSumR", _gridWeightsTemp);
        cmd.SetComputeTextureParam(cs, kernel, "_VelocityOldW", _gridOldVelocity);
        cmd.SetComputeTextureParam(cs, kernel, "_GridSDFR", _gridSDF);
        cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);

        var mouseRay = _cam.ScreenPointToRay(Input.mousePosition);
        cmd.SetComputeVectorParam(cs,"_RayOrigin", mouseRay.origin);
        cmd.SetComputeVectorParam(cs,"_RayDirection", mouseRay.direction);

        var height = Mathf.Tan(_cam.fieldOfView * 0.5f * Mathf.Deg2Rad) * 2f;
        var width = height * Screen.width / Screen.height;
        var mousePlane = ((float3)Input.mousePosition).xy / new float2(Screen.width, Screen.height) - 0.5f;
        mousePlane *= new float2(width, height);
        mousePlane *= _orbitCamera.Distance;
        var cameraViewMatrix = _cam.worldToCameraMatrix;
        var cameraRight = new float3(cameraViewMatrix[0], cameraViewMatrix[4], cameraViewMatrix[8]);
        var cameraUp = new float3(cameraViewMatrix[1], cameraViewMatrix[5], cameraViewMatrix[9]);
        var mouseVelocity = (mousePlane - _lastMousePlane) / Time.smoothDeltaTime;
        if (Input.GetMouseButton(0) || Input.GetMouseButton(1) || Input.GetMouseButton(2) || Time.frameCount <= 1)
            mouseVelocity = float2.zero;
        _lastMousePlane = mousePlane;
        var mouseAxisVelocity = mouseVelocity.x * cameraRight + mouseVelocity.y * cameraUp;
        cmd.SetComputeVectorParam(cs, "_MouseForceParameter", new float4(mouseAxisVelocity * mouseForce, mouseForceRange));
        
        cmd.SetComputeVectorParam(cs, "_Gravity", new Vector4(0f, -9f, 0f, 0f));
        cmd.SetComputeFloatParam(cs, "_MaxVelocity", maxVelocity);
        kernel = _kernelSplatForce;
        cmd.SetComputeTextureParam(cs, kernel, "_GridTypesR", _gridTypes);
        cmd.SetComputeTextureParam(cs, kernel, "_VelocityOldR", _gridOldVelocity);
        cmd.SetComputeTextureParam(cs, kernel, "_VelocityW", _gridVelocity);
        cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);
    }

    private void Projection(CommandBuffer cmd)
    {
        var cs = projectionCs;
        SetParams(cmd, cs);

        int kernel = _kernelDivergence;
        
        cmd.SetComputeTextureParam(cs, kernel, "_GridTypesR", _gridTypes);
        cmd.SetComputeTextureParam(cs, kernel, "_VelocityR", _gridVelocity);
        cmd.SetComputeTextureParam(cs, kernel, "_DivergenceW", _gridDivergencePymaid[0]);
        cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);

        MGPCG(cmd);
        
        kernel = _kernelUpdateVelocity;
        cmd.SetComputeTextureParam(cs, kernel, "_GridTypesR", _gridTypes);
        cmd.SetComputeTextureParam(cs, kernel, "_PressureR", _gridPressurePymaid[0]);
        cmd.SetComputeTextureParam(cs, kernel, "_CoefficientsR", _gridCoefficientPymaid[0]);
        cmd.SetComputeTextureParam(cs, kernel, "_VelocityW", _gridVelocity);
        cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);
    }

    private void GridToParticle(CommandBuffer cmd)
    {
        var cs = G2PCs;
        SetParams(cmd, cs);
        cmd.SetComputeFloatParam(cs, "_Flipness", flipness);
        cmd.SetComputeFloatParam(cs, "_AirFlipness", airFlipness);
        cmd.SetComputeFloatParam(cs, "_SprayAirMix", sprayAirMix);
        int kernel = _kernelG2P;
        cmd.SetComputeBufferParam(cs, kernel, "_CounterR", _counterBuffer);
        cmd.SetComputeTextureParam(cs, kernel, "_VelocityR", _gridVelocity);
        cmd.SetComputeTextureParam(cs, kernel, "_VelocityOldR", _gridOldVelocity);
        cmd.SetComputeTextureParam(cs, kernel, "_GridPhaseR", _gridPhase);
        cmd.SetComputeBufferParam(cs, kernel, "_Particles", _particles.Read);
        cmd.SetComputeVectorParam(cs, "_Gravity", new Vector4(0f, -9f, 0f, 0f));
        cmd.DispatchCompute(cs, kernel, _pGroupThreadsX, 1, 1);
        
        // block-structured advection with the velocity tile staged in groupshared
        kernel = _kernelAdvectionBlock;
        cmd.SetComputeTextureParam(cs, kernel, "_VelocityR", _gridVelocity);
        cmd.SetComputeTextureParam(cs, kernel, "_GridPhaseR", _gridPhase);
        cmd.SetComputeBufferParam(cs, kernel, "_Particles", _particles.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_BlockParticleRangeR", _blockParticleRange);
        cmd.DispatchCompute(cs, kernel, GridSize.x / 8, GridSize.y / 8, GridSize.z / 8);
        
        kernel = _kernelGridAdvection;
        cmd.SetComputeTextureParam(cs, kernel, "_VelocityR", _gridVelocity);
        cmd.SetComputeTextureParam(cs, kernel, "_VelocityOldW", _gridOldVelocity);
        cmd.SetComputeTextureParam(cs, kernel, "_GridTypesR", _gridTypes);
        cmd.SetComputeTextureParam(cs, kernel, "_GridSDFR", _gridSDF);
        cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);
    }

    private void PrepareForRenderParticles(CommandBuffer cmd)
    {
        var cs = initCs;
        SetParams(cmd, cs);
        int kernel = _kernelRendering;
        cmd.SetComputeBufferParam(cs, kernel, "_CounterR", _counterBuffer);
        cmd.SetComputeBufferParam(cs, kernel, "_Args", _particleRenderingBufferWithArgs);
        cmd.SetComputeBufferParam(cs, kernel, "_CounterR", _counterBuffer);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesR", _particles.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesRender", _particleRendering);
        cmd.DispatchCompute(cs, kernel, _pGroupThreadsX, 1, 1);
    }

    private void PrepareForRenderingMesh(CommandBuffer cmd)
    {
        var cs = initCs;
        cmd.SetComputeVectorParam(cs, "_Size", new Vector4(GridSize.x, GridSize.y, GridSize.z, 0));
        cmd.SetComputeTextureParam(cs, 2, "_Src", _gridOldVelocity);
        cmd.SetComputeTextureParam(cs, 2, "_Dst", _gridVelocity);
        cmd.DispatchCompute(cs, 2, GridSize.x / 8, GridSize.y / 8, GridSize.z / 8);
        
        cs = mcCs;
        
        cmd.SetComputeVectorParam(cs, "_Size", new Vector4(GridSize.x, GridSize.y, GridSize.z, 0));
        cmd.SetComputeIntParam(cs, "_BufferSize", _vertBufferSize);
        cmd.SetComputeFloatParam(cs, "_Target", threshold);
        cmd.SetComputeFloatParam(cs, "_CellSize", GridSpacing);
        
        // clear vertex counter
        cmd.SetComputeBufferParam(cs, 0, "_Counter", _argsBuffer);
        cmd.DispatchCompute(cs, 0, 1, 1, 1);
        
        //Make the mesh verts
        
        cmd.SetComputeTextureParam(cs, 1, "_Voxels", _gridOldVelocity);
        cmd.SetComputeBufferParam(cs, 1, "_Buffer", _verticesBuffer);
        cmd.SetComputeBufferParam(cs, 1, "_Counter", _argsBuffer);
        
        cmd.DispatchCompute(cs, 1, GridSize.x / 8 + 1, GridSize.y / 8, GridSize.z / 8 + 1);
    }

    // Level 0 of the V-cycle works on the CG *correction* (Z) with the
    // residual (R) as its right-hand side, so the cycle applies a fixed
    // linear M^-1 to r. The solution V lives in _gridPressurePymaid[0] and is
    // only touched by the CG update and the velocity projection.
    private GPUTexture3D MgPressure(int level) => level == 0 ? _gridZ : _gridPressurePymaid[level];
    private GPUTexture3D MgRhs(int level) => level == 0 ? _gridResidual : _gridDivergencePymaid[level];

    private void MGPCG(CommandBuffer cmd)
    {
        var cs = solverCs;

        // Adaptive budget: chosen from the previous frame's read-back residual.
        int iterations = adaptiveSolve
            ? Mathf.Clamp(_nextPcgIterations, 1, PcgIterations)
            : PcgIterations;
        _lastIterations = iterations;

        cmd.SetComputeFloatParam(cs, "_h", GridSpacing);
        cmd.SetComputeFloatParam(cs, "_h2", GridSpacing * GridSpacing);
        cmd.SetComputeFloatParam(cs, "_ih2", 1f / GridSpacing / GridSpacing);
        cmd.SetComputeFloatParam(cs, "_Omega", smootherOmega);

        int3 groups = GridSize / 8;
        cmd.SetComputeVectorParam(cs, "_size", new Vector3(GridSize.x, GridSize.y, GridSize.z));
        cmd.SetComputeIntParam(cs, "_PartialX", groups.x);
        cmd.SetComputeIntParam(cs, "_PartialY", groups.y);
        cmd.SetComputeIntParam(cs, "_PartialCount", groups.x * groups.y * groups.z);
        // Level-0 coefficients are static for the whole solve (Restrict only
        // writes levels >= 1), so pack them once per frame and reuse them
        // across every PCG iteration's V-cycle.
        if (_usePackedLevel0) PackLevel0Coefficients(cmd);

        // R = b - A V (V was cleared with the grid, so this is b on entry) and
        // Z = 0: the first V-cycle below is already a cold, linear M^-1.
        cmd.SetComputeTextureParam(cs, _kernelResidual, "_pressure", _gridPressurePymaid[0]);
        cmd.SetComputeTextureParam(cs, _kernelResidual, "_b", _gridDivergencePymaid[0]);
        cmd.SetComputeTextureParam(cs, _kernelResidual, "_coefficients", _gridCoefficientPymaid[0]);
        cmd.SetComputeTextureParam(cs, _kernelResidual, "_RW", _gridResidual);
        cmd.SetComputeTextureParam(cs, _kernelResidual, "_ZW", _gridZ);
        cmd.DispatchCompute(cs, _kernelResidual, groups.x, groups.y, groups.z);
        ProjectResidualMean(cmd);

        // Z = M^-1 R, P = Z, rz = r . z
        MultigridCycle(cmd, 0, cycleMu);
        cmd.CopyTexture(_gridZ, _gridP);
        Dot(cmd, 0, _gridResidual, _gridZ);

        var pIn = _gridP;
        var pOut = _gridPAux;
        int rzOld = 0;

        for (int iter = 0; iter < iterations; iter++)
        {
            int rzNew = rzOld == 0 ? 2 : 0;

            // Ap = A P, and pAp accumulated in the same pass (Dirichlet form)
            cmd.SetComputeTextureParam(cs, _kernelLaplace, "_p", pIn);
            cmd.SetComputeTextureParam(cs, _kernelLaplace, "_coefficients", _gridCoefficientPymaid[0]);
            cmd.SetComputeTextureParam(cs, _kernelLaplace, "_Ap", _gridLaplace);
            cmd.SetComputeBufferParam(cs, _kernelLaplace, "_dotPartialsW", _dotPartials);
            cmd.DispatchCompute(cs, _kernelLaplace, groups.x, groups.y, groups.z);
            DotFinal(cmd, 1);

            // V += alpha P, R -= alpha Ap, Z = 0 for the next cold cycle
            cmd.SetComputeIntParam(cs, "_RzOld", rzOld);
            cmd.SetComputeIntParam(cs, "_Iter", iter);
            cmd.SetComputeTextureParam(cs, _kernelUpdateVR, "_pR", pIn);
            cmd.SetComputeTextureParam(cs, _kernelUpdateVR, "_ApR", _gridLaplace);
            cmd.SetComputeTextureParam(cs, _kernelUpdateVR, "_VW", _gridPressurePymaid[0]);
            cmd.SetComputeTextureParam(cs, _kernelUpdateVR, "_RW", _gridResidual);
            cmd.SetComputeTextureParam(cs, _kernelUpdateVR, "_ZW", _gridZ);
            cmd.SetComputeBufferParam(cs, _kernelUpdateVR, "_counterR", _dotBuffer);
            cmd.SetComputeBufferParam(cs, _kernelUpdateVR, "_diagW", _solverDiag);
            cmd.DispatchCompute(cs, _kernelUpdateVR, groups.x, groups.y, groups.z);

            if (iter == iterations - 1) break;

            // Remove the nullspace component before the next V-cycle.
            ProjectResidualMean(cmd);

            // Z = M^-1 R, rz_new = r . z, P = Z + beta P
            MultigridCycle(cmd, 0, cycleMu);
            Dot(cmd, rzNew, _gridResidual, _gridZ);

            cmd.SetComputeIntParam(cs, "_RzOld", rzOld);
            cmd.SetComputeIntParam(cs, "_RzNew", rzNew);
            cmd.SetComputeIntParam(cs, "_Iter", iter);
            cmd.SetComputeTextureParam(cs, _kernelUpdateP, "_pR", pIn);
            cmd.SetComputeTextureParam(cs, _kernelUpdateP, "_pW", pOut);
            cmd.SetComputeTextureParam(cs, _kernelUpdateP, "_zR", _gridZ);
            cmd.SetComputeBufferParam(cs, _kernelUpdateP, "_counterR", _dotBuffer);
            cmd.SetComputeBufferParam(cs, _kernelUpdateP, "_diagW", _solverDiag);
            cmd.DispatchCompute(cs, _kernelUpdateP, groups.x, groups.y, groups.z);

            var swap = pIn;
            pIn = pOut;
            pOut = swap;
            rzOld = rzNew;
        }

        // Neither the crash capture nor the adaptive budget needs anything
        // else, so skip the whole epilogue when both are off.
        if (!captureCrash && !adaptiveSolve) return;

        // Recompute the TRUE residual b - A p after this frame's iterations
        // (the CG-updated one drifts with roundoff) and put ||r||^2 into
        // slot 3 for the readback.
        cmd.SetComputeTextureParam(cs, _kernelResidual, "_pressure", _gridPressurePymaid[0]);
        cmd.SetComputeTextureParam(cs, _kernelResidual, "_b", _gridDivergencePymaid[0]);
        cmd.SetComputeTextureParam(cs, _kernelResidual, "_coefficients", _gridCoefficientPymaid[0]);
        cmd.SetComputeTextureParam(cs, _kernelResidual, "_RW", _gridResidual);
        cmd.SetComputeTextureParam(cs, _kernelResidual, "_ZW", _gridZ);
        cmd.DispatchCompute(cs, _kernelResidual, groups.x, groups.y, groups.z);
        Dot(cmd, 3, _gridResidual, _gridResidual);
        // ||b||^2 for the relative early-stop criterion (slot 4).
        Dot(cmd, 4, _gridDivergencePymaid[0], _gridDivergencePymaid[0]);
    }

    // Two dispatches: stage 1 writes one float per 8^3 block, stage 2 sums
    // them and *stores* the total into slot `slot` of _dotBuffer, so the slot
    // needs no pre-clearing.
    private void Dot(CommandBuffer cmd, int slot, RenderTexture lhs, RenderTexture rhs)
    {
        var cs = solverCs;
        int3 groups = GridSize / 8;

        cmd.SetComputeTextureParam(cs, _kernelDot, "_lhs", lhs);
        cmd.SetComputeTextureParam(cs, _kernelDot, "_rhs", rhs);
        cmd.SetComputeBufferParam(cs, _kernelDot, "_dotPartialsW", _dotPartials);
        cmd.DispatchCompute(cs, _kernelDot, groups.x, groups.y, groups.z);

        DotFinal(cmd, slot);
    }

    // Stage 2 only — for dots whose partials the previous dispatch already
    // wrote (Laplace fuses p.Ap into its own pass).
    private void DotFinal(CommandBuffer cmd, int slot)
    {
        var cs = solverCs;
        cmd.SetComputeIntParam(cs, "_Index", slot);
        cmd.SetComputeBufferParam(cs, _kernelDotFinal, "_dotPartialsR", _dotPartials);
        cmd.SetComputeBufferParam(cs, _kernelDotFinal, "_counterW", _dotBuffer);
        cmd.DispatchCompute(cs, _kernelDotFinal, 1, 1, 1);
    }

    // Remove a constant nullspace component of R. PF's pressure operator is
    // all-Neumann (every in-domain cell is FLUID), so a global constant is in
    // its nullspace; the V-cycle cannot reduce it and CG stalls. With
    // regionProjection on, the air and water means are removed separately —
    // those modes are only NEAR-null, so that changes the solution (see the
    // field comment); with it off (default) everything lands in the "water"
    // bucket and only the global mean is removed.
    private void ProjectResidualMean(CommandBuffer cmd)
    {
        var cs = solverCs;
        int3 groups = GridSize / 8;

        cmd.SetComputeTextureParam(cs, _kernelResidualSum, "_RW", _gridResidual);
        cmd.SetComputeBufferParam(cs, _kernelResidualSum, "_dotPartialsW", _dotPartials);
        cmd.DispatchCompute(cs, _kernelResidualSum, groups.x, groups.y, groups.z);
        DotFinal(cmd, 3);

        cmd.SetComputeTextureParam(cs, _kernelProjectResidual, "_RW", _gridResidual);
        cmd.SetComputeBufferParam(cs, _kernelProjectResidual, "_counterR", _dotBuffer);
        cmd.DispatchCompute(cs, _kernelProjectResidual, groups.x, groups.y, groups.z);
    }

    // μ-cycle (1 = V, 2 = W, 3 = F). A coarse solve is just
    // Restrict -> recurse -> Prolongate; Restrict recomputes the coarse RHS
    // from the current fine residual and zeroes the coarse pressure, so
    // calling it again after a Prolongate is a valid second coarse solve.
    // Each recursive solve is symmetric, so the μ-cycle prerequisite for CG
    // (symmetric M^-1) still holds.
    private void MultigridCycle(CommandBuffer cmd, int level, int mu)
    {
        var cs = solverCs;
        int top = MGLevel - 1;
        int3 res = GridSize >> level;
        cmd.SetComputeVectorParam(cs, "_size", new Vector3(res.x, res.y, res.z));

        if (level == top)
        {
            cmd.SetComputeTextureParam(cs, _kernelSymmetricSmooth, "_x", _gridPressurePymaid[top]);
            cmd.SetComputeTextureParam(cs, _kernelSymmetricSmooth, "_b", _gridDivergencePymaid[top]);
            cmd.SetComputeTextureParam(cs, _kernelSymmetricSmooth, "_coefficients", _gridCoefficientPymaid[top]);
            cmd.DispatchCompute(cs, _kernelSymmetricSmooth, 1, 1, 1);
            return;
        }

        if (level == 0 && _usePackedLevel0) PackedPreSmooth(cmd);
        else PreSmooth(cmd, 3, level);

        for (int k = 0; k < mu; k++)
        {
            cmd.SetComputeVectorParam(cs, "_size", new Vector3(res.x, res.y, res.z));
            cmd.SetComputeTextureParam(cs, _kernelRestrict, "_af", _gridCoefficientPymaid[level]);
            cmd.SetComputeTextureParam(cs, _kernelRestrict, "_ac", _gridCoefficientPymaid[level + 1]);
            cmd.SetComputeTextureParam(cs, _kernelRestrict, "_rf", MgRhs(level));
            cmd.SetComputeTextureParam(cs, _kernelRestrict, "_rc", _gridDivergencePymaid[level + 1]);
            cmd.SetComputeTextureParam(cs, _kernelRestrict, "_efR", MgPressure(level));
            cmd.SetComputeTextureParam(cs, _kernelRestrict, "_ecW", _gridPressurePymaid[level + 1]);
            cmd.DispatchCompute(cs, _kernelRestrict,
                res.x / 16, res.y / 16, res.z / 16);

            MultigridCycle(cmd, level + 1, mu);

            cmd.SetComputeVectorParam(cs, "_size", new Vector3(res.x, res.y, res.z));
            cmd.SetComputeTextureParam(cs, _kernelProlongate, "_af", _gridCoefficientPymaid[level]);
            cmd.SetComputeTextureParam(cs, _kernelProlongate, "_efW", MgPressure(level));
            cmd.SetComputeTextureParam(cs, _kernelProlongate, "_ecR", _gridPressurePymaid[level + 1]);
            cmd.DispatchCompute(cs, _kernelProlongate,
                res.x / 8, res.y / 8, res.z / 8);
        }

        cmd.SetComputeVectorParam(cs, "_size", new Vector3(res.x, res.y, res.z));
        if (level == 0 && _usePackedLevel0) PackedPostSmooth(cmd);
        else PostSmooth(cmd, 3, level);
    }

    private void PreSmooth(CommandBuffer cmd, int iter, int level)
    {
        int3 res = GridSize >> level;
        var cs = solverCs;
        cmd.SetComputeTextureParam(cs, _kernelSmoothRed, "_x", MgPressure(level));
        cmd.SetComputeTextureParam(cs, _kernelSmoothRed, "_b", MgRhs(level));
        cmd.SetComputeTextureParam(cs, _kernelSmoothRed, "_coefficients", _gridCoefficientPymaid[level]);
        cmd.SetComputeTextureParam(cs, _kernelSmoothBlack, "_x", MgPressure(level));
        cmd.SetComputeTextureParam(cs, _kernelSmoothBlack, "_b", MgRhs(level));
        cmd.SetComputeTextureParam(cs, _kernelSmoothBlack, "_coefficients", _gridCoefficientPymaid[level]);

        for (int i = 0; i < iter; i++)
        {
            cmd.DispatchCompute(cs, _kernelSmoothRed,
                res.x / 8, res.y / 8, res.z / 8);
            cmd.DispatchCompute(cs, _kernelSmoothBlack,
                res.x / 8, res.y / 8, res.z / 8);
        }
    }

    private void PostSmooth(CommandBuffer cmd, int iter, int level)
    {
        int3 res = GridSize >> level;
        var cs = solverCs;
        cmd.SetComputeTextureParam(cs, _kernelSmoothRed, "_x", MgPressure(level));
        cmd.SetComputeTextureParam(cs, _kernelSmoothRed, "_b", MgRhs(level));
        cmd.SetComputeTextureParam(cs, _kernelSmoothRed, "_coefficients", _gridCoefficientPymaid[level]);
        cmd.SetComputeTextureParam(cs, _kernelSmoothBlack, "_x", MgPressure(level));
        cmd.SetComputeTextureParam(cs, _kernelSmoothBlack, "_b", MgRhs(level));
        cmd.SetComputeTextureParam(cs, _kernelSmoothBlack, "_coefficients", _gridCoefficientPymaid[level]);

        for (int i = 0; i < iter; i++)
        {
            cmd.DispatchCompute(cs, _kernelSmoothBlack,
                res.x / 8, res.y / 8, res.z / 8);
            cmd.DispatchCompute(cs, _kernelSmoothRed,
                res.x / 8, res.y / 8, res.z / 8);
        }
    }
    // ------------------------------------------------------------------
    // Level-0 packed red/black smoother. Pressure is converted to/from the
    // packed per-color layout around the two level-0 smoothing blocks; the
    // rest of the V-cycle (Restrict, coarse levels, Prolongate) stays
    // interleaved. Coefficients are packed once per frame in MGPCG().
    // ------------------------------------------------------------------
    // 64 threads per packed group. Each 16^3 block has 512 words per
    // colour, split into eight 64-word chunks (gid.x = blockX * 8 + chunk).
    private int3 PackedWordGroups =>
        new int3((GridSize.x / 16) * 8, GridSize.y / 16, GridSize.z / 16);

    private void PackLevel0Coefficients(CommandBuffer cmd)
    {
        var cs = _packedCs;
        int3 groups = PackedWordGroups;
        cmd.SetComputeVectorParam(cs, "_size", new Vector3(GridSize.x, GridSize.y, GridSize.z));
        cmd.SetComputeIntParam(cs, "_PackedWordCount", PackedWordCount);
        cmd.SetComputeTextureParam(cs, _kernelPackedPackCoefficients, "_coefficients", _gridCoefficientPymaid[0]);
        cmd.SetComputeBufferParam(cs, _kernelPackedPackCoefficients, "_PackC", _packedC);
        for (int color = 0; color < 2; color++)
        {
            cmd.SetComputeIntParam(cs, "_PackedColor", color);
            cmd.DispatchCompute(cs, _kernelPackedPackCoefficients, groups.x, groups.y, groups.z);
        }
    }

    private void PackedPreSmooth(CommandBuffer cmd)
    {
        var cs = _packedCs;
        int3 groups = PackedWordGroups;
        cmd.SetComputeVectorParam(cs, "_size", new Vector3(GridSize.x, GridSize.y, GridSize.z));
        cmd.SetComputeIntParam(cs, "_PackedWordCount", PackedWordCount);
        cmd.SetComputeFloatParam(cs, "_h2", GridSpacing * GridSpacing);
        cmd.SetComputeFloatParam(cs, "_Omega", smootherOmega);

        // Z is zero on entry to a V-cycle (Residual / UpdateVR clear it), so
        // clear both halves of the packed pressure instead of packing it. The
        // RHS is packed once here and reused by the post-smooth.
        cmd.SetComputeBufferParam(cs, _kernelPackedClearPressure, "_PackedRedP", _packedRedP);
        cmd.SetComputeBufferParam(cs, _kernelPackedClearPressure, "_PackedBlackP", _packedBlackP);
        cmd.DispatchCompute(cs, _kernelPackedClearPressure, groups.x, groups.y, groups.z);
        PackPackedRhs(cmd);

        for (int i = 0; i < 3; i++)
        {
            DispatchPackedSmooth(cmd, 0);
            DispatchPackedSmooth(cmd, 1);
        }

        UnpackPackedPressure(cmd);
    }

    private void PackedPostSmooth(CommandBuffer cmd)
    {
        var cs = _packedCs;
        int3 groups = PackedWordGroups;
        cmd.SetComputeVectorParam(cs, "_size", new Vector3(GridSize.x, GridSize.y, GridSize.z));
        cmd.SetComputeIntParam(cs, "_PackedWordCount", PackedWordCount);
        cmd.SetComputeFloatParam(cs, "_h2", GridSpacing * GridSpacing);
        cmd.SetComputeFloatParam(cs, "_Omega", smootherOmega);

        // Prolongate wrote the interleaved Z; pack it and smooth again.
        PackPackedPressure(cmd);

        // Adjoint of the pre-smooth order (R,B) is (B,R); CG needs the
        // V-cycle to stay symmetric.
        for (int i = 0; i < 3; i++)
        {
            DispatchPackedSmooth(cmd, 1);
            DispatchPackedSmooth(cmd, 0);
        }

        UnpackPackedPressure(cmd);
    }

    // color 0 = red pass (own red, opposite black), 1 = black pass.
    private void DispatchPackedSmooth(CommandBuffer cmd, int color)
    {
        var cs = _packedCs;
        int3 groups = PackedWordGroups;
        int kernel = color == 0 ? _kernelPackedSmoothRed : _kernelPackedSmoothBlack;
        cmd.SetComputeBufferParam(cs, kernel, "_SmoothOwnP", color == 0 ? _packedRedP : _packedBlackP);
        cmd.SetComputeBufferParam(cs, kernel, "_SmoothOppP", color == 0 ? _packedBlackP : _packedRedP);
        cmd.SetComputeBufferParam(cs, kernel, "_SmoothB", _packedB);
        cmd.SetComputeBufferParam(cs, kernel, "_SmoothC", _packedC);
        cmd.DispatchCompute(cs, kernel, groups.x, groups.y, groups.z);
    }

    private void PackPackedRhs(CommandBuffer cmd)
    {
        var cs = _packedCs;
        int3 groups = PackedWordGroups;
        cmd.SetComputeTextureParam(cs, _kernelPackedPackRhs, "_b", MgRhs(0));
        cmd.SetComputeBufferParam(cs, _kernelPackedPackRhs, "_PackB", _packedB);
        for (int color = 0; color < 2; color++)
        {
            cmd.SetComputeIntParam(cs, "_PackedColor", color);
            cmd.DispatchCompute(cs, _kernelPackedPackRhs, groups.x, groups.y, groups.z);
        }
    }

    private void PackPackedPressure(CommandBuffer cmd)
    {
        var cs = _packedCs;
        int3 groups = PackedWordGroups;
        cmd.SetComputeTextureParam(cs, _kernelPackedPackPressure, "_x", _gridZ);
        for (int color = 0; color < 2; color++)
        {
            cmd.SetComputeIntParam(cs, "_PackedColor", color);
            cmd.SetComputeBufferParam(cs, _kernelPackedPackPressure, "_PackP",
                color == 0 ? _packedRedP : _packedBlackP);
            cmd.DispatchCompute(cs, _kernelPackedPackPressure, groups.x, groups.y, groups.z);
        }
    }

    private void UnpackPackedPressure(CommandBuffer cmd)
    {
        var cs = _packedCs;
        int3 groups = PackedWordGroups;
        cmd.SetComputeTextureParam(cs, _kernelPackedUnpackPressure, "_x", _gridZ);
        for (int color = 0; color < 2; color++)
        {
            cmd.SetComputeIntParam(cs, "_PackedColor", color);
            cmd.SetComputeBufferParam(cs, _kernelPackedUnpackPressure, "_UnpackP",
                color == 0 ? _packedRedP : _packedBlackP);
            cmd.DispatchCompute(cs, _kernelPackedUnpackPressure, groups.x, groups.y, groups.z);
        }
    }

    private void SetParams(CommandBuffer cmd, ComputeShader cs)
    {
        cmd.SetComputeVectorParam(cs, "_GridMin", new Vector3(0, 0, 0));
        cmd.SetComputeVectorParam(cs, "_GridSize", new Vector3(GridSize.x, GridSize.y, GridSize.z));
        cmd.SetComputeIntParam(cs, "_NumParticles", ParticlesBufferSize);
        cmd.SetComputeIntParam(cs, "_NumCells", GridSize.x * GridSize.y * GridSize.z);
        cmd.SetComputeFloatParam(cs, "_CellSize", GridSpacing);
        cmd.SetComputeFloatParam(cs, "_InvCellSize", 1f / GridSpacing);
        cmd.SetComputeFloatParam(cs, "_DeltaTime", 1f / (_slowDown ? 600f : 60f));
        cmd.SetComputeIntParam(cs, "_NumPartitions", DivRoundUp(NumGrids, 512));
    }
    
    private static int DivRoundUp(int x, int y)
    {
        return (x + y - 1) / y;
    }

    private void OnDestroy()
    {
        _particles.Dispose();
        _particleRendering.Dispose();
        _particleID.Dispose();
        _particleHash.Dispose();
        
        _gridParticleRange.Dispose();
        _blockParticleRange.Dispose();
        _gridVelocity.Dispose();
        _gridOldVelocity.Dispose();
        _gridTypes.Dispose();
        _gridLaplace.Dispose();
        _gridP.Dispose();
        _gridZ.Dispose();
        _gridResidual.Dispose();
        _gridPAux.Dispose();
        _gridSDF.Dispose();
        _gridPhase.Dispose();
        _counterBuffer.Dispose();
        _scanFlags.Dispose();
        
        _gridSeed.Dispose();
        
        foreach (var buffer in _gridDivergencePymaid)
            buffer.Dispose();
        
        foreach (var buffer in _gridPressurePymaid)
            buffer.Dispose();
        
        foreach (var buffer in _gridCoefficientPymaid)
            buffer.Dispose();
        
        _gridWeightsTemp.Dispose();
        _dotBuffer.Dispose();
        _dotPartials.Dispose();
        _solverDiag.Dispose();
        _packedRedP?.Dispose();
        _packedBlackP?.Dispose();
        _packedB?.Dispose();
        _packedC?.Dispose();

        _particleRenderingBufferWithArgs.Dispose();
        
        _argsBuffer.Dispose();
        _verticesBuffer.Dispose();
        
        Destroy(_material);
    }
}
