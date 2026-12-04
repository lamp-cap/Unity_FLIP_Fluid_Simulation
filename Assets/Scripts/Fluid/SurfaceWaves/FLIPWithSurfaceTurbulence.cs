using Abecombe.GPUUtil;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;

namespace SurfaceWaves
{
    public partial class FLIPWithSurfaceTurbulence : MonoBehaviour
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

        // Which surface-detail system rides on top of the base solver this
        // frame. Mutually exclusive by construction: they all fight for the
        // same frame budget, and the two mesh displacers both rewrite the MC
        // vertex buffer. Each system's Step/Apply self-gates on the frozen
        // copy below, so the frame flow can call them unconditionally.
        public enum SurfaceDetailMode
        {
            None,
            SurfaceTurbulence, // Mercier et al. 2015 point cloud
            BandWaves,         // damped wave eq. on the SDF band
            WaveCurves,        // Skrivan et al. 2019 Lagrangian wave packets
        }

        [Header("Base")]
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

        [Range(0.5f, 1)]
        public float damping = 0.6667f;
        [Range(0, 1)]
        public float flipness;
        [Range(0f, 5f)] 
        public float mouseForce = 1;
        [Range(0f, 5f)] 
        public float mouseForceRange = 2;
    
        [Range(0, 2)]
        public float threshold = 0.5f;

        public bool drawBaseParticles = false;
        public DrawType drawType;

        // Fixed PCG budget. Each iteration costs one full V-cycle (the
        // preconditioner) plus one Laplace + two dots — the main solver knob.
        [Range(1, 8)]
        public int pcgIterations = 4;

        // Logs (rz, pAp, alpha, beta) once per CG iteration (async readback).
        public bool debugSolverDots;

        [Header("Surface Detail")]
        [Tooltip("Which surface-detail system runs on top of the base solver. Replaces the old enableSurfaceTurbulence/enableBandWaves/enableWaveCurves bools.")]
        public SurfaceDetailMode surfaceDetail = SurfaceDetailMode.SurfaceTurbulence;

        // Frozen copy of surfaceDetail, taken once in Start. The active path
        // is fixed for the whole run: runtime edits to surfaceDetail are
        // ignored, and only the selected system ever initializes.
        private SurfaceDetailMode _surfaceDetail = SurfaceDetailMode.None;

        public Material meshMat;
        public Material digitMat;
    
        private Material _material;
    
        private readonly GPUDoubleBuffer<Particle> _particles = new();
        private readonly GPUBuffer<float4> _particleRendering = new();
    
        private readonly GPUDoubleBuffer<uint> _particleID = new();
        private readonly GPUDoubleBuffer<uint> _particleHash = new();
        private readonly GPUDoubleBuffer<uint2> _gridParticleRange = new();
        private readonly GPUBuffer<uint2> _blockParticleRange = new();
    
        private readonly GPUBuffer<uint> _scanFlags = new();
        private readonly GPUBuffer<int> _gridWeightsTemp = new();
    
        private readonly GPUTexture3D _gridTypes = new();
        private readonly GPUTexture3D _gridVelocity = new();
        private readonly GPUTexture3D _gridOldVelocity = new();
        private readonly GPUTexture3D[] _gridCoefficientPymaid = new GPUTexture3D[MGLevel];
        private readonly GPUTexture3D[] _gridDivergencePymaid = new GPUTexture3D[MGLevel];
        private readonly GPUTexture3D[] _gridPressurePymaid = new GPUTexture3D[MGLevel];
        // PCG working set, full-res float (half precision stalls the CG scalars
        // once the preconditioned residual is ~1e-3 of its initial value; see
        // the note in PhaseFieldFLIP.cs). V stays in _gridPressurePymaid[0].
        private readonly GPUTexture3D _gridLaplace = new();   // A p
        private readonly GPUTexture3D _gridP = new();         // direction
        private readonly GPUTexture3D _gridZ = new();         // M^-1 r (V-cycle level 0)
        private readonly GPUTexture3D _gridResidual = new();  // b - A x
        private readonly GPUTexture3D _gridPAux = new();      // direction ping-pong
        private readonly GPUTexture3D _gridSDF = new();

        private readonly GPUDoubleTexture3D _gridSeed = new();

        private ComputeBuffer _argsBuffer;
        private ComputeBuffer _verticesBuffer;

        private ComputeBuffer _dotBuffer;
        private ComputeBuffer _dotPartials;
        private ComputeBuffer _solverDiag;
        private ComputeBuffer _counterBuffer;
    
        private const int ParticlesBufferSize = 256 * 128 * 100;
        private const float InitScale = 0.7f;
        private static readonly int3 GridSize = new int3(256, 128, 128);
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
        private int _kernelSplatP2G;
        private int _kernelNormalize;
        private int _kernelSplatForce;

        private int _kernelDivergence;
        private int _kernelUpdateVelocity;
        private int _kernelG2P;
        private int _kernelAdvection;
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

        private const int _pGroupThreadsX = ((ParticlesBufferSize) + 127) / 128;
        // Every GROUP_THREADS_D3 kernel dispatched with _gGroupThreads here
        // (Normalize / AddForce in SplatParticleToGrid, Divergence /
        // UpdateVelocity in PressureProjection, plus the NB-side
        // ResampleParticles / JFA / CountingSort / GridToParticle / BandWaves)
        // includes NBFlipUtils.hlsl, i.e. [numthreads(8,8,8)] —
        // (GridSize+7)/8 covers the domain exactly once. Do NOT widen these
        // dispatches: UpdateVelocity is an in-place read-modify-write of
        // _VelocityW, so over-dispatch is a data race that applies the
        // pressure gradient several times per cell and kills flow.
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
            // The CG working set is full float. Half precision multiplies its
            // relative error into the CG scalars every iteration; the
            // preconditioned residual then stalls at ~1e-3 of its initial value
            // and alpha/beta run away. V (the output) stays half.
            _gridLaplace.Init(GridSize, RenderTextureFormat.RFloat);   // A p
            _gridP.Init(GridSize, RenderTextureFormat.RFloat);         // direction
            _gridZ.Init(GridSize, RenderTextureFormat.RFloat);         // M^-1 r
            _gridResidual.Init(GridSize, RenderTextureFormat.RFloat);  // b - A x
            _gridPAux.Init(GridSize, RenderTextureFormat.RFloat);      // direction ping-pong
            _gridSDF.Init(GridSize, RenderTextureFormat.RHalf);
            _gridSeed.Init(GridSize, RenderTextureFormat.RInt);
        
            for (int i = 0; i < MGLevel; i++)
            {
                _gridPressurePymaid[i] = new GPUTexture3D();
                _gridPressurePymaid[i].Init(GridSize >> i, RenderTextureFormat.RHalf);
                _gridDivergencePymaid[i] = new GPUTexture3D();
                _gridDivergencePymaid[i].Init(GridSize >> i, RenderTextureFormat.RHalf);
                _gridCoefficientPymaid[i] = new GPUTexture3D();
                _gridCoefficientPymaid[i].Init(GridSize >> i, RenderTextureFormat.ARGBHalf);
            }
        
            _gridWeightsTemp.Init(NumGrids * 7);
            // 0/2: rz ping-pong, 1: pAp — floats (see MGPCG.compute)
            _dotBuffer = new ComputeBuffer(4, sizeof(float));
            // per-iteration (rz, pAp, alpha, beta) records for debugSolverDots
            _solverDiag = new ComputeBuffer(4 * 8, sizeof(float));
            // one partial per Dot dispatch group, reduced by DotFinal
            _dotPartials = new ComputeBuffer(
                (GridSize.x / 8) * (GridSize.y / 8) * (GridSize.z / 8), sizeof(float));
            _counterBuffer = new ComputeBuffer(1, sizeof(uint));
            _counterBuffer.SetData(new uint[] { 0 });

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
            _kernelSplatP2G = splatP2GCs.FindKernel("P2G");
            _kernelNormalize = splatP2GCs.FindKernel("Normalize");
            _kernelSplatForce = splatP2GCs.FindKernel("AddForce");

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
            _kernelAdvection = G2PCs.FindKernel("Advection");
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
            _mpb.SetVector("_SlowColor", new Color(0f, 0.32f, 0.7735849f, 1f));
            _mpb.SetVector("_FastColor", new Color(0.5999911f, 0.7552593f, 0.9150943f, 1f));
            _mpb.SetVector("_VelocityRange", new Vector2(2f, 8f));
            _mpb.SetFloat("_FresnelPower", 0.3f);
        
            _material = new Material(Shader.Find("ParticleRendering/ParticleInstance"));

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

            // Freeze the mode: every runtime gate reads _surfaceDetail, so
            // Inspector edits mid-play change nothing until the next run.
            _surfaceDetail = surfaceDetail;

            if (_surfaceDetail == SurfaceDetailMode.SurfaceTurbulence)
                InitSurfaceTurbulence();

            // Cheap SDF-band alternative to the surface turbulence point cloud
            // (see FLIPWithSurfaceTurbulence.BandWaves.cs). The compute shader
            // must be assigned on the component.
            if (_surfaceDetail == SurfaceDetailMode.BandWaves)
                InitBandWaves();

            // Lagrangian wave packets on the free surface (Skrivan et al.
            // 2019, see FLIPWithSurfaceTurbulence.WaveCurves.cs).
            if (_surfaceDetail == SurfaceDetailMode.WaveCurves)
                InitWaveCurves();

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
        
            Simulation();
            if (drawBaseParticles)
            {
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

            DrawSurfacePoints();
            DrawWaveCurves();
            PollSurfaceDiagnostics();
            PollBandWaveStats();
            PollWaveCurveStats();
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

            // Live count is GPU-resident; this is a ~1 Hz poll purely for display
            // (PollSurfaceDiagnostics). Nothing dispatches off it.
            if (_surfaceDetail == SurfaceDetailMode.SurfaceTurbulence)
                GUI.Label(new Rect(10, 50, 700, 20),
                    $"Surface points: ~{_liveCountApprox} / {maxSurfacePoints}" +
                    (_overflowTotal > 0 ? $"  (dropped {_overflowTotal})" : ""), _labelStyle);

            if (_surfaceDetail == SurfaceDetailMode.WaveCurves)
                GUI.Label(new Rect(10, 50, 700, 20), _wcStatsText, _labelStyle);

            // Band-wave diagnostics, refreshed by the same gated 1 Hz poll.
            if (_surfaceDetail == SurfaceDetailMode.BandWaves)
                GUI.Label(new Rect(10, 90, 700, 20), _bandWaveStatsText, _labelStyle);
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
            // try/finally so an exception cannot leak the CommandBuffer. Without it a
            // throw anywhere below skips Release, and the pool leaks one buffer per
            // frame until VRAM runs out — which surfaces as an unrelated-looking
            // "CreateCommittedResource failed (887a0005)" and a hard crash, tens of
            // seconds after the actual error.
            try
            {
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

                    // Runs on the post-advection coarse positions while
                    // _gridParticleRange still describes the pre-advection layout the
                    // _particlesPrev snapshot was taken in.
                    SurfaceTurbulenceStep(cmd);

                    BandWavesStep(cmd);

                    StepWaveCurves(cmd);
                }

                cmd.BeginSample("Rendering");
                if (drawType == DrawType.Mesh)
                    PrepareForRenderingMesh(cmd);
                else
                    PrepareForRenderParticles(cmd);
                cmd.EndSample("Rendering");

                // swap slots: this frame's write buffer/count becomes the
                // read side that Update's DrawWaveCurves renders
                SwapWaveCurves();

                Graphics.ExecuteCommandBuffer(cmd);
            }
            finally
            {
                cmd.Clear();
                CommandBufferPool.Release(cmd);
            }

            if (debugSolverDots)
                AsyncGPUReadback.Request(_solverDiag, request =>
                {
                    if (request.hasError) return;
                    var d = request.GetData<float>();
                    // One record per CG step: rz is r.z (must shrink every
                    // iteration), pAp is p.Ap (must stay negative for this
                    // negative-definite operator), beta = rz'/rz (must be < 1).
                    var sb = new System.Text.StringBuilder("PCG");
                    for (int i = 0; i < pcgIterations; i++)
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

        private void InitParticles()
        {
            initCs.SetFloat("_Scale", InitScale);
            initCs.SetFloat("_CellSize", GridSpacing);
            initCs.SetFloat("_InvCellSize", 1f / GridSpacing);
            initCs.SetInt("_NumParticles", ParticlesBufferSize);
            // Both init blocks sit flush in opposite floor corners rather than
            // floating. A suspended block exposes all six faces, and InitSurfacePoints
            // seeds every one of them — so the surface point count peaked at startup
            // with the bottom and side faces, which a settled liquid never needs.
            //
            // Extent is fixed by the Morton fill: half of ParticlesBufferSize reaches
            // coord 127 on each axis, so 127 * GridSpacing * _Scale = 17.78 world
            // units per side. Cell 0 is the wall (ResampleParticles.compute GetType
            // returns SOLID out of bounds), so the first fluid cell is at GridSpacing.
            const float blockExtent = 127f * GridSpacing * InitScale;
            float3 domain = (float3)GridSize * GridSpacing;
            float lo = GridSpacing;
            float3 nearCorner = new float3(lo, lo, lo);
            float3 farCorner = new float3(domain.x - lo - blockExtent, lo,
                                          domain.z - lo - blockExtent);
            initCs.SetVector("_InitMin0", new float4(nearCorner, 1));
            initCs.SetVector("_InitMin1", new float4(farCorner, 1));
            initCs.SetVector("_GridSize", new Vector4(GridSize.x, GridSize.y, GridSize.z, 1));
            initCs.SetBuffer(_kernelInitParticles, "_ParticlesW", _particles.Read);
            initCs.SetBuffer(_kernelInitParticles, "_ParticlesIDW", _particleID.Read);
            initCs.Dispatch(_kernelInitParticles, ParticlesBufferSize / 128, 1, 1);
        
            var cmd = CommandBufferPool.Get("FLIP");
            cmd.Clear();
        
            SetParams(cmd, initCs);
        
            cmd.SetComputeVectorParam(initCs, "_Start", new Vector4(20, 1, 1, 0));
            cmd.SetComputeVectorParam(initCs, "_End", new Vector4(240, 80, 120, 0));
            cmd.SetComputeTextureParam(initCs, _kernelInitSDF, "_GridSDFW", _gridSDF);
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
            cmd.SetComputeBufferParam(cs, kernel, "_ParticlesRangeR", _gridParticleRange.Read);
            cmd.SetComputeBufferParam(cs, kernel, "_ParticlesIDR", _particleID.Read);
            cmd.SetComputeBufferParam(cs, kernel, "_ParticlesR", _particles.Read);
            cmd.SetComputeBufferParam(cs, kernel, "_ParticlesW", _particles.Write);
            cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);
        
            _particles.Swap();
        
            kernel = _kernelSetGridType;
            cmd.SetComputeTextureParam(cs, kernel, "_GridSDFR", _gridSDF);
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
        
            int kernel = _kernelSetGridType;
            cmd.SetComputeTextureParam(cs, kernel, "_GridSDFR", _gridSDF);
            cmd.SetComputeBufferParam(cs, kernel, "_ParticlesRangeR", _gridParticleRange.Read);
            cmd.SetComputeTextureParam(cs, kernel, "_GridTypesW", _gridTypes);
            cmd.SetComputeTextureParam(cs, kernel, "_GridCoefficientW", _gridCoefficientPymaid[0]);
            cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);
        
            kernel = _kernelSetGridLevel;
            cmd.SetComputeTextureParam(cs, kernel, "_GridTypesR", _gridTypes);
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

            // build per-block particle ranges from the Morton per-cell ranges
            int kernel = _kernelBlockRange;
            cmd.SetComputeBufferParam(cs, kernel, "_ParticlesRangeR", _gridParticleRange.Read);
            cmd.SetComputeBufferParam(cs, kernel, "_BlockParticleRangeW", _blockParticleRange);
            cmd.DispatchCompute(cs, kernel, _blockParticleRange.Size, 1, 1);

            // clear the fixed-point accumulator (NumCells * 7 ints)
            kernel = _kernelClearGridWeight;
            cmd.SetComputeBufferParam(cs, kernel, "_WeightsSumW", _gridWeightsTemp);
            cmd.DispatchCompute(cs, kernel, NumGrids / 256, 1, 1);

            // scatter particles into the grid, one group per 8x8x8 block
            kernel = _kernelSplatP2G;
            cmd.SetComputeBufferParam(cs, kernel, "_BlockParticleRangeR", _blockParticleRange);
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
            cmd.SetComputeFloatParam(cs, "_Damping", damping);

            int kernel = _kernelDivergence;
        
            cmd.SetComputeTextureParam(cs, kernel, "_GridTypesR", _gridTypes);
            cmd.SetComputeTextureParam(cs, kernel, "_VelocityR", _gridVelocity);
            cmd.SetComputeTextureParam(cs, kernel, "_DivergenceW", _gridDivergencePymaid[0]);
            cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);

            MGPCG(cmd);
        
            kernel = _kernelUpdateVelocity;
            cmd.SetComputeTextureParam(cs, kernel, "_GridTypesR", _gridTypes);
            cmd.SetComputeTextureParam(cs, kernel, "_PressureR", _gridPressurePymaid[0]);
            cmd.SetComputeTextureParam(cs, kernel, "_VelocityW", _gridVelocity);
            cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);
        }

        private void GridToParticle(CommandBuffer cmd)
        {
            var cs = G2PCs;
            SetParams(cmd, cs);
            cmd.SetComputeFloatParam(cs, "_Flipness", flipness);
            int kernel = _kernelG2P;
            cmd.SetComputeBufferParam(cs, kernel, "_CounterR", _counterBuffer);
            cmd.SetComputeTextureParam(cs, kernel, "_VelocityR", _gridVelocity);
            cmd.SetComputeTextureParam(cs, kernel, "_VelocityOldR", _gridOldVelocity);
            cmd.SetComputeBufferParam(cs, kernel, "_Particles", _particles.Read);
            cmd.DispatchCompute(cs, kernel, _pGroupThreadsX, 1, 1);

            // surface advection needs (curPos - prevPos) per coarse particle
            SnapshotCoarseParticles(cmd);

            kernel = _kernelAdvection;
            cmd.SetComputeBufferParam(cs, kernel, "_CounterR", _counterBuffer);
            cmd.SetComputeTextureParam(cs, kernel, "_VelocityR", _gridVelocity);
            cmd.SetComputeBufferParam(cs, kernel, "_Particles", _particles.Read);
            cmd.DispatchCompute(cs, kernel, _pGroupThreadsX, 1, 1);
        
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

            // Ripple displacement on the freshly built vertices. WaveCurves
            // no longer participates here — it draws its own ribbons in
            // Update (DrawWaveCurves) over the undisplaced mesh. The pass
            // self-gates on surfaceDetail (and bandWaveDisplaceMesh).
            BandWaveDisplaceMeshPass(cmd);
        }

        // Level 0 of the V-cycle works on the CG *correction* (Z) with the
        // residual (R) as its right-hand side, so the cycle applies a fixed
        // linear M^-1 to r. The solution V lives in _gridPressurePymaid[0] and
        // is only touched by the CG update and the velocity projection.
        private GPUTexture3D MgPressure(int level) => level == 0 ? _gridZ : _gridPressurePymaid[level];
        private GPUTexture3D MgRhs(int level) => level == 0 ? _gridResidual : _gridDivergencePymaid[level];

        private void MGPCG(CommandBuffer cmd)
        {
            var cs = solverCs;

            cmd.SetComputeFloatParam(cs, "_h", GridSpacing);
            cmd.SetComputeFloatParam(cs, "_h2", GridSpacing * GridSpacing);
            cmd.SetComputeFloatParam(cs, "_ih2", 1f / GridSpacing / GridSpacing);

            int3 groups = GridSize / 8;
            cmd.SetComputeVectorParam(cs, "_size", new Vector3(GridSize.x, GridSize.y, GridSize.z));
            cmd.SetComputeIntParam(cs, "_PartialX", groups.x);
            cmd.SetComputeIntParam(cs, "_PartialY", groups.y);
            cmd.SetComputeIntParam(cs, "_PartialCount", groups.x * groups.y * groups.z);

            // R = b - A V and Z = 0: the first V-cycle below is already a cold,
            // linear M^-1. V may be warm-started; the residual is computed from
            // whatever V holds.
            cmd.SetComputeTextureParam(cs, _kernelResidual, "_pressure", _gridPressurePymaid[0]);
            cmd.SetComputeTextureParam(cs, _kernelResidual, "_b", _gridDivergencePymaid[0]);
            cmd.SetComputeTextureParam(cs, _kernelResidual, "_coefficients", _gridCoefficientPymaid[0]);
            cmd.SetComputeTextureParam(cs, _kernelResidual, "_RW", _gridResidual);
            cmd.SetComputeTextureParam(cs, _kernelResidual, "_ZW", _gridZ);
            cmd.DispatchCompute(cs, _kernelResidual, groups.x, groups.y, groups.z);

            // Z = M^-1 R, P = Z, rz = r . z
            MultigridVCycle(cmd);
            cmd.CopyTexture(_gridZ, _gridP);
            Dot(cmd, 0, _gridResidual, _gridZ);

            var pIn = _gridP;
            var pOut = _gridPAux;
            int rzOld = 0;

            for (int iter = 0; iter < pcgIterations; iter++)
            {
                int rzNew = rzOld == 0 ? 2 : 0;

                // Ap = A P
                cmd.SetComputeTextureParam(cs, _kernelLaplace, "_p", pIn);
                cmd.SetComputeTextureParam(cs, _kernelLaplace, "_coefficients", _gridCoefficientPymaid[0]);
                cmd.SetComputeTextureParam(cs, _kernelLaplace, "_Ap", _gridLaplace);
                // The shader still writes its fused Dirichlet-form energy here;
                // we bind the buffer but ignore it (see the Dot below).
                cmd.SetComputeBufferParam(cs, _kernelLaplace, "_dotPartialsW", _dotPartials);
                cmd.DispatchCompute(cs, _kernelLaplace, groups.x, groups.y, groups.z);

                // pAp = P . (A P) must be the *direct* dot for a free-surface
                // operator: the air-side faces contribute |diag| * p_i^2 to
                // p.Ap but carry no stored face coefficient, so the shader's
                // fused energy (which only sees stored off-diagonals)
                // under-counts |p.Ap|. alpha = rz/pAp then overshoots, and
                // more CG iterations make it worse. PF_FLIP can use the fused
                // form because its operator has no Dirichlet faces.
                Dot(cmd, 1, pIn, _gridLaplace);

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

                if (iter == pcgIterations - 1) break;

                // Z = M^-1 R, rz_new = r . z, P = Z + beta P
                MultigridVCycle(cmd);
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
        }

        // Two dispatches: stage 1 writes one float per 8^3 block, stage 2 sums
        // them and *stores* the total into slot `slot` of _dotBuffer, so the
        // slot needs no pre-clearing.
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

        private void MultigridVCycle(CommandBuffer cmd)
        {
            var cs = solverCs;

            int top = MGLevel - 1;
            for (int i = 0; i < top; i++)
            {
                int3 res = GridSize >> i;
                cmd.SetComputeVectorParam(cs, "_size", new Vector3(res.x, res.y, res.z));
                PreSmooth(cmd, 3, i);

                cmd.SetComputeTextureParam(cs, _kernelRestrict, "_af", _gridCoefficientPymaid[i]);
                cmd.SetComputeTextureParam(cs, _kernelRestrict, "_ac", _gridCoefficientPymaid[i + 1]);
                cmd.SetComputeTextureParam(cs, _kernelRestrict, "_rf", MgRhs(i));
                cmd.SetComputeTextureParam(cs, _kernelRestrict, "_rc", _gridDivergencePymaid[i + 1]);
                cmd.SetComputeTextureParam(cs, _kernelRestrict, "_efR", MgPressure(i));
                cmd.SetComputeTextureParam(cs, _kernelRestrict, "_ecW", _gridPressurePymaid[i + 1]);
                cmd.DispatchCompute(cs, _kernelRestrict,
                    res.x / 16, res.y / 16, res.z / 16);
            }

            cmd.SetComputeTextureParam(cs, _kernelSymmetricSmooth, "_x", _gridPressurePymaid[top]);
            cmd.SetComputeTextureParam(cs, _kernelSymmetricSmooth, "_b", _gridDivergencePymaid[top]);
            cmd.SetComputeTextureParam(cs, _kernelSymmetricSmooth, "_coefficients", _gridCoefficientPymaid[top]);
            cmd.DispatchCompute(cs, _kernelSymmetricSmooth, 1, 1, 1);

            for (int i = top - 1; i >= 0; i--)
            {
                int3 res = GridSize >> i;
                cmd.SetComputeVectorParam(cs, "_size", new Vector3(res.x, res.y, res.z));
                cmd.SetComputeTextureParam(cs, _kernelProlongate, "_af", _gridCoefficientPymaid[i]);
                cmd.SetComputeTextureParam(cs, _kernelProlongate, "_efW", MgPressure(i));
                cmd.SetComputeTextureParam(cs, _kernelProlongate, "_ecR", _gridPressurePymaid[i + 1]);
                cmd.DispatchCompute(cs, _kernelProlongate,
                    res.x / 8, res.y / 8, res.z / 8);
                PostSmooth(cmd, 3, i);
            }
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
        private void SetParams(CommandBuffer cmd, ComputeShader cs)
        {
            cmd.SetComputeVectorParam(cs, "_GridMin", new Vector3(0, 0, 0));
            cmd.SetComputeVectorParam(cs, "_GridSize", new Vector3(GridSize.x, GridSize.y, GridSize.z));
            cmd.SetComputeIntParam(cs, "_NumParticles", ParticlesBufferSize);
            cmd.SetComputeIntParam(cs, "_NumCells", GridSize.x * GridSize.y * GridSize.z);
            cmd.SetComputeFloatParam(cs, "_CellSize", GridSpacing);
            cmd.SetComputeFloatParam(cs, "_InvCellSize", 1f / GridSpacing);
            cmd.SetComputeFloatParam(cs, "_DeltaTime", 1f / (_slowDown ? 300f : 60f));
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
            _counterBuffer.Dispose();
            _dotPartials.Dispose();
            _solverDiag.Dispose();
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

            _particleRenderingBufferWithArgs.Dispose();
        
            _argsBuffer.Dispose();
            _verticesBuffer.Dispose();

            // Unconditional: DisposeSurfaceTurbulence self-guards on _surfaceInited,
            // so this stays correct even if surfaceDetail changes between runs
            // after a successful init (or cleared by the memory guard).
            DisposeSurfaceTurbulence();

            // Same self-guarding pattern for the band-wave buffers.
            DisposeBandWaves();

            // And the wave-curve buffers/material (~38 MB at default sizes) —
            // without this every play session leaks them (native GPU memory,
            // reclaimed only by domain reload).
            DisposeWaveCurves();

            Destroy(_material);
        }
    }
}
