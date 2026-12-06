using Abecombe.GPUUtil;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;
#if UNITY_EDITOR
using UnityEditor;
#endif

/// <summary>
/// GPU two-phase band test. Rebuilds the SDF from moving particles and
/// transfers velocity through the packed level-0 MAC grid. The drop test
/// uses pure PIC and RK2 at a fixed timestep with a fixed particle population.
/// </summary>
public partial class AdaptiveBand3DGPU : MonoBehaviour
{
    private struct Particle
    {
        public uint2 Position;
        public uint2 Velocity;
    }

    [Header("Solver")]
    public MultiresMatrix3DGPU solver;

    [Header("Layout (must match the solver)")]
    public int gridWidth = 8;
    public const int baseBlockWidth = 16;
    public int pyramidLevels = 5;
    public int restLevel = 2;
    [Tooltip("Water below this fine y. 0 = GridSize.y/2.")]
    public int splitY = 72;
    [Tooltip("Block is level 0 when any cell has |SDF| < band.")]
    public float band = 3.5f;

    [Header("Particles")]
    public int particlePool = 3_000_000;

    [Header("Solver settings")]
    public bool fCycle = false;
    [Range(1, 3)] public int cycleMu = 1;
    [Range(0.5f, 1.5f)] public float omega = 1f;
    [Range(0, 128)] public int coarseIterations = 64;
    public int sweeps = 3;
    public float tolerance = 1e-4f;
    public int maxIterations = 30;

    [Header("Drop transfer test")]
    public bool runDropTestOnStart;
    public bool pauseSimulation;
    [Min(0.1f)] public float dropSpeed = 2f;
    [Min(2)] public int dropSteps = 240;

    [Header("Projection test (fixed layout)")]
    public bool runFixedLayoutOnStart;
    [Min(1)] public int fixedLayoutSteps = 30;
    public float fixedLayoutGravity = -9.81f;

    [Header("Rendering")]
    public bool drawParticles = true;
    public bool showAir = true;
    [Min(0.001f)] public float renderScale = 0.2f;
    [Range(0.1f, 1f)] public float particleRadius = 0.5f;

    private readonly GPUBuffer<float4> _particleRendering = new();
    private ComputeBuffer _renderArgs;
    private Material _particleMaterial;
    private MaterialPropertyBlock _renderProperties;
    private int _kernelRendering;
    private float _renderDomainSize;
#if UNITY_EDITOR
    private double _nextEditorDropStep;
#endif

    private const float DropDt = 1f / 30f;
    private const float VelocityTolerance = 0.03f;
    private const int StencilHalo = 2;
    private const int StatCount = 7;

    private int FineRes => gridWidth * baseBlockWidth;
    private int Blocks => gridWidth * gridWidth * gridWidth;
    private int NumGrids => FineRes * FineRes * FineRes;
    private int3 GridSize => new int3(FineRes, FineRes, FineRes);
    private const float GridSpacing = 1f;

    private readonly GPUDoubleBuffer<Particle> _particles = new();
    private readonly GPUDoubleBuffer<uint> _particleID = new();
    private readonly GPUDoubleBuffer<uint> _particleHash = new();
    private readonly GPUDoubleBuffer<uint> _gridParticleRange = new();
    private readonly GPUBuffer<uint2> _blockParticleRange = new();
    private readonly GPUBuffer<uint> _scanFlags = new();
    private readonly GPUBuffer<int> _gridWeightsTemp = new();

    private readonly GPUBuffer<float3> _fineVelocity = new();
    // The advected face flux is stored in the solver's base-block order.
    private ComputeBuffer _advectedGridFlux;
    // PF's shared spawner and the legacy one-shot solve use textures.
    private readonly GPUTexture3D _gridVelocity = new();
    private readonly GPUTexture3D _gridOldVelocity = new();
    private readonly GPUTexture3D _gridCoefficient = new();

    // Textures remain uniform for SDF/Phase/Types (easier for JFA and classification)
    private readonly GPUTexture3D _gridTypes = new();
    private readonly GPUTexture3D _gridSDF = new();
    private readonly GPUTexture3D _gridPhase = new();
    private readonly GPUTexture3D _gridDivergence = new();
    private readonly GPUDoubleTexture3D _gridSeed = new();

    private ComputeBuffer _counterBuffer;
    private ComputeBuffer _blockLevels, _bandLevels, _fineBlockInfos, _dropStats;
    private readonly uint[] _particleCount = new uint[1];
    // Transfer misses, max velocity error, RK2 misses, min/max y,
    // interface faces, and interface faces outside L0.
    private readonly uint[] _stats = new uint[StatCount];
    private int[] _levels, _previousLevels;
    private int _dropStep, _promoted, _demoted;
    private float _firstMinY, _firstMaxY, _maxVelocityError;
    private bool _dropRunning;

    private int _kernelInitSDF, _kernelParticlesCounterInit;
    private int _kernelClearGrid, _kernelCounting, _kernelClearScanFlagsSort, _kernelScanRange, _kernelRearrange;
    private int _kernelClassifyPhase, _kernelSetGridType, _kernelSetGridLevel, _kernelClearScanFlags,
        _kernelParticlesCounter, _kernelResampleParticles;
    private int _kernelInitSeeds, _kernelJFA6Pass, _kernelFinalDistance;
    private int _kernelBlockRange, _kernelClearGridWeight, _kernelSplatP2GBucket, _kernelSplatP2GDensityBucket,
        _kernelNormalize, _kernelSplatForce;
    private int _kernelDivergence;
    private int _kernelLevelFromBand, _kernelRingLevels, _kernelClearVelocity;
    private int _kernelG2P, _kernelAdvectParticles, _kernelCheckInterface;
    private int _kernelInitDropVelocity, _kernelFineBlockInfo, _kernelFullStencil, _kernelNormalizeFine;

    private int3 _gGroupThreads;
    private int _pGroupThreadsX;

    private const string ShaderAssetPath = "AdaptiveBand3D/ShaderAssets";
    private AdaptiveBand3DShaderAssets _shaderAssets;

    private ComputeShader initCs => _shaderAssets.initialization;
    private ComputeShader countingSortCs => _shaderAssets.countingSort;
    private ComputeShader NBCs => _shaderAssets.resampleParticles;
    private ComputeShader JFACs => _shaderAssets.jumpFlood;
    private ComputeShader splatP2GCs => _shaderAssets.splatParticleToGrid;
    private ComputeShader projectionCs => _shaderAssets.pressureProjection;
    private ComputeShader blockCs => _shaderAssets.blockLayout;
    private ComputeShader g2pCs => _shaderAssets.gridToParticle;
    private ComputeShader advectionCs => _shaderAssets.advection;

    private void OnEnable() => LoadShaderAssets();

    private bool LoadShaderAssets()
    {
        if (_shaderAssets == null)
            _shaderAssets = Resources.Load<AdaptiveBand3DShaderAssets>(ShaderAssetPath);
        if (_shaderAssets != null) return true;

        Debug.LogError($"[Band3D] could not load Resources/{ShaderAssetPath}", this);
        return false;
    }

    private void Start()
    {
        if (!LoadShaderAssets()) return;
        // if (runFixedLayoutOnStart) RunFixedLayoutSeries();
        else if (runDropTestOnStart) RunDropTest();
    }

    private enum RunMode { Drop, Projection, Legacy, FixedSeries }

    private void Initialize(RunMode mode)
    {
        _gGroupThreads = (GridSize + new int3(7, 7, 7)) / new int3(8, 8, 8);
        _pGroupThreadsX = DivRoundUp(particlePool, 128);

        _particles.Init(particlePool);
        _particleID.Init(particlePool);
        _particleHash.Init(particlePool);
        _gridParticleRange.Init(NumGrids);
        _blockParticleRange.Init(NumGrids / 512);
        _scanFlags.Init(DivRoundUp(NumGrids, 512) + 2);
        _gridWeightsTemp.Init(NumGrids * 7);

        _gridVelocity.Init(GridSize, RenderTextureFormat.ARGBHalf);
        _gridCoefficient.Init(GridSize, RenderTextureFormat.ARGBHalf);
        if (mode != RunMode.Legacy) _fineVelocity.Init(NumGrids);
        else _gridOldVelocity.Init(GridSize, RenderTextureFormat.ARGBHalf);

        // Textures remain uniform for easier JFA/classification
        _gridTypes.Init(GridSize, RenderTextureFormat.RInt);
        _gridSDF.Init(GridSize, RenderTextureFormat.RHalf);
        _gridPhase.Init(GridSize, RenderTextureFormat.RInt);
        _gridDivergence.Init(GridSize, RenderTextureFormat.RFloat);
        _gridSeed.Init(GridSize, RenderTextureFormat.RInt);

        _counterBuffer = new ComputeBuffer(1, sizeof(uint));
        _counterBuffer.SetData(new uint[] { 0 });
        _blockLevels = new ComputeBuffer(Blocks, sizeof(int));

        _bandLevels = new ComputeBuffer(Blocks, sizeof(int));
        if (mode != RunMode.Legacy)
            _fineBlockInfos = new ComputeBuffer(Blocks, 2 * sizeof(int));
        if (mode == RunMode.Drop)
            _dropStats = new ComputeBuffer(StatCount, sizeof(uint));
        FindKernels(mode);
        InitializeRendering();
        InitParticles(mode);
    }

    private void FindKernels(RunMode mode)
    {
        _kernelInitSDF = initCs.FindKernel(mode == RunMode.FixedSeries ? "InitLevelX" : "InitLevel");
        _kernelParticlesCounterInit = initCs.FindKernel("ParticlesCounter");

        _kernelClearGrid = countingSortCs.FindKernel("ClearGrid");
        _kernelCounting = countingSortCs.FindKernel("Counting");
        _kernelClearScanFlagsSort = countingSortCs.FindKernel("ClearScanFlags");
        _kernelScanRange = countingSortCs.FindKernel("ScanRange");
        _kernelRearrange = countingSortCs.FindKernel("Rearrange");

        _kernelClassifyPhase = NBCs.FindKernel("ClassifyGridPhase");
        _kernelSetGridType = NBCs.FindKernel("SetGridType");
        _kernelSetGridLevel = NBCs.FindKernel("SetGridLevel");
        _kernelParticlesCounter = NBCs.FindKernel("ParticlesCounter");
        _kernelClearScanFlags = NBCs.FindKernel("ClearScanFlags");
        _kernelResampleParticles = NBCs.FindKernel("ResampleParticles");

        _kernelInitSeeds = JFACs.FindKernel("InitSeeds");
        _kernelJFA6Pass = JFACs.FindKernel("JFA6Pass");
        _kernelFinalDistance = JFACs.FindKernel("FinalDistance");

        _kernelBlockRange = splatP2GCs.FindKernel("BlockRange");
        _kernelClearGridWeight = splatP2GCs.FindKernel("ClearGridWeight");
        _kernelLevelFromBand = blockCs.FindKernel("LevelFromBand");
        _kernelRingLevels = blockCs.FindKernel("RingLevels");
        _kernelClearVelocity = blockCs.FindKernel("ClearVelocity");
        if (mode != RunMode.Legacy)
        {
            _kernelFullStencil = splatP2GCs.FindKernel("P2GBucketFullStencil");
            _kernelNormalizeFine = splatP2GCs.FindKernel(mode == RunMode.FixedSeries ? "NormalizeFineBlocksWithCoverage" : "NormalizeFineBlocks");
            _kernelInitDropVelocity = blockCs.FindKernel("InitDropVelocity");
            _kernelFineBlockInfo = blockCs.FindKernel("BuildFineBlockInfo");
        }
        if (mode == RunMode.Drop)
        {
            _kernelG2P = g2pCs.FindKernel("G2P");
            _kernelCheckInterface = g2pCs.FindKernel("CheckInterfaceCoverage");
            _kernelAdvectParticles = advectionCs.FindKernel("AdvectParticles");
        }
        else if (mode == RunMode.Legacy)
        {
            _kernelSplatP2GBucket = splatP2GCs.FindKernel("P2GBucket");
            _kernelSplatP2GDensityBucket = splatP2GCs.FindKernel("P2GDensityBucket");
            _kernelNormalize = splatP2GCs.FindKernel("Normalize");
            _kernelSplatForce = splatP2GCs.FindKernel("AddForce");
            _kernelDivergence = projectionCs.FindKernel("CalcDivergence");
        }
    }

    // ---------------------------------------------------------------- init
    private void InitParticles(RunMode mode)
    {
        var cmd = CommandBufferPool.Get("Band3D-Init");
        cmd.SetComputeTextureParam(blockCs, _kernelClearVelocity, "_VelocityW", _gridVelocity);
        DispatchGrid(cmd, blockCs, _kernelClearVelocity);
        if (mode == RunMode.Legacy)
        {
            cmd.SetComputeTextureParam(blockCs, _kernelClearVelocity, "_VelocityW", _gridOldVelocity);
            DispatchGrid(cmd, blockCs, _kernelClearVelocity);
        }

        SetParams(cmd, initCs);

        // two-phase level: signed SDF seeds at the interface + phase texture
        cmd.SetComputeIntParam(initCs, "_SplitY", splitY);
        cmd.SetComputeTextureParam(initCs, _kernelInitSDF, "_GridSDFW", _gridSDF);
        cmd.SetComputeTextureParam(initCs, _kernelInitSDF, "_GridPhaseW", _gridPhase);
        DispatchGrid(cmd, initCs, _kernelInitSDF);
        RebuildDistance(cmd);
        if (mode == RunMode.FixedSeries)
        {
            int kernel = initCs.FindKernel("InitParticlesSideBySide");
            cmd.SetComputeIntParam(initCs, "_ParticleLayers", FixedLayers);
            cmd.SetComputeBufferParam(initCs, kernel, "_ParticlesW", _particles.Read);
            cmd.SetComputeBufferParam(initCs, kernel, "_CounterW", _counterBuffer);
            cmd.DispatchCompute(initCs, kernel, DivRoundUp(FixedParticleCount, 128), 1, 1);
        }
        else
        {
            ClearResampleCounter(cmd);
            cmd.SetComputeTextureParam(initCs, _kernelParticlesCounterInit, "_GridSDFR", _gridSDF);
            cmd.SetComputeBufferParam(initCs, _kernelParticlesCounterInit, "_PartitionScanDescriptors", _scanFlags);
            cmd.SetComputeBufferParam(initCs, _kernelParticlesCounterInit, "_CounterW", _counterBuffer);
            cmd.SetComputeBufferParam(initCs, _kernelParticlesCounterInit, "_ParticlesIDW", _particleID.Read);
            cmd.SetComputeBufferParam(initCs, _kernelParticlesCounterInit, "_ParticlesRangeW", _gridParticleRange.Write);
            cmd.DispatchCompute(initCs, _kernelParticlesCounterInit, DivRoundUp(NumGrids, 512), 1, 1);
            _gridParticleRange.Swap();

            SpawnParticles(cmd);
        }
        if (mode == RunMode.Drop) SeedDownwardVelocity(cmd, dropSpeed);
        PrepareParticleRendering(cmd);
        Graphics.ExecuteCommandBuffer(cmd);
        CommandBufferPool.Release(cmd);
    }

    private void SeedDownwardVelocity(CommandBuffer cmd, float speed)
    {
        cmd.SetComputeFloatParam(blockCs, "_DropSpeed", speed);
        BindParticles(cmd, blockCs, _kernelInitDropVelocity);
        cmd.DispatchCompute(blockCs, _kernelInitDropVelocity, _pGroupThreadsX, 1, 1);
    }

    private void InitializeRendering()
    {
        var shader = _shaderAssets.particleRendering;
        if (shader == null || !shader.isSupported)
        {
            if (drawParticles)
                Debug.LogWarning("[Band3D] PF_FLIP particle rendering shader is missing or unsupported", this);
            return;
        }

        _kernelRendering = initCs.FindKernel("PrepareForRendering");
        _renderDomainSize = FineRes * GridSpacing;
        _particleRendering.Init(particlePool);
        _renderArgs = new ComputeBuffer(1, 4 * sizeof(uint), ComputeBufferType.IndirectArguments);
        _renderArgs.SetData(new uint[] { 0, 1, 0, 0 });
        _particleMaterial = new Material(shader) { hideFlags = HideFlags.HideAndDontSave };
        _renderProperties = new MaterialPropertyBlock();
        _renderProperties.SetBuffer("_ParticleRenderingBuffer", _particleRendering.Data);
        _renderProperties.SetColor("_SlowColor", new Color(0.02f, 0.124f, 0.375f, 1f));
        _renderProperties.SetColor("_FastColor", new Color(0.6f, 0.755f, 0.915f, 1f));
        _renderProperties.SetFloat("_FresnelPower", 0.3f);
        _renderProperties.SetVector("_VelocityRange", new Vector4(2f, 8f, 0f, 0f));
        RenderPipelineManager.beginCameraRendering += DrawParticlePreview;
    }

    private void PrepareParticleRendering(CommandBuffer cmd)
    {
        if (_renderArgs == null) return;
        cmd.SetComputeFloatParam(initCs, "_CellSize", GridSpacing);
        cmd.SetComputeBufferParam(initCs, _kernelRendering, "_CounterR", _counterBuffer);
        cmd.SetComputeBufferParam(initCs, _kernelRendering, "_ParticlesR", _particles.Read);
        cmd.SetComputeBufferParam(initCs, _kernelRendering, "_ParticlesRender", _particleRendering);
        cmd.SetComputeBufferParam(initCs, _kernelRendering, "_Args", _renderArgs);
        cmd.DispatchCompute(initCs, _kernelRendering, _pGroupThreadsX, 1, 1);
    }

    private void DrawParticlePreview(ScriptableRenderContext context, Camera camera)
    {
        if (!isActiveAndEnabled || !drawParticles || _particleMaterial == null ||
            (camera.cameraType != CameraType.Game && camera.cameraType != CameraType.SceneView)) return;

        float scale = Mathf.Max(0.001f, renderScale);
        float radius = particleRadius * GridSpacing * scale;
        float size = _renderDomainSize * scale;
        var bounds = new Bounds(Vector3.one * (size * 0.5f), Vector3.one * (size + 2f * radius));
        _renderProperties.SetFloat("_ParticleRenderScale", scale);
        _renderProperties.SetFloat("_Radius", radius);
        _renderProperties.SetFloat("_ShowAir", showAir ? 1f : 0f);
        _renderProperties.SetFloat("_NearClipPlane", camera.nearClipPlane);
        Graphics.DrawProceduralIndirect(_particleMaterial, bounds, MeshTopology.Points, _renderArgs,
            0, camera, _renderProperties, ShadowCastingMode.Off, false, gameObject.layer);
    }

    [ContextMenu("Run L0 Drop Transfer Test")]
    public void RunDropTest()
    {
        if (!ValidateSetup(RunMode.Drop)) return;
        ReleaseBuffers();
        Initialize(RunMode.Drop);
        _counterBuffer.GetData(_particleCount);
        if (_particleCount[0] != 48u * (uint)(FineRes * FineRes))
        {
            Debug.LogError($"[Band3D drop] unexpected initial particle count {_particleCount[0]}", this);
            ReleaseBuffers();
            return;
        }

        _levels = new int[Blocks];
        _previousLevels = new int[Blocks];
        _dropStep = _promoted = _demoted = 0;
        _maxVelocityError = 0;
        _dropRunning = true;
#if UNITY_EDITOR
        if (!Application.isPlaying)
        {
            if (Application.isBatchMode)
            {
                while (_dropRunning) StepDrop();
            }
            else
            {
                _nextEditorDropStep = EditorApplication.timeSinceStartup;
                EditorApplication.update += StepEditorPreview;
                SceneView.RepaintAll();
            }
        }
#endif
    }

    private void Update()
    {
        if (pauseSimulation) return;
        // if (_fixedSeries != null) StepFixedLayoutSeries();
        else if (_dropRunning) StepDrop();
    }

#if UNITY_EDITOR
    private void StepEditorPreview()
    {
        if (!_dropRunning || !isActiveAndEnabled || EditorApplication.isPlayingOrWillChangePlaymode)
        {
            EditorApplication.update -= StepEditorPreview;
            return;
        }

        double now = EditorApplication.timeSinceStartup;
        if (pauseSimulation || now < _nextEditorDropStep) return;
        _nextEditorDropStep = now + DropDt;
        StepDrop();
        SceneView.RepaintAll();
    }
#endif

    private void StepDrop()
    {
        System.Array.Clear(_stats, 0, _stats.Length);
        _stats[3] = uint.MaxValue;
        _dropStats.SetData(_stats);

        var cmd = CommandBufferPool.Get("Band3D-Drop");
        BuildLut(cmd);
        RebuildInterface(cmd);
        BlockLevels(cmd, StencilHalo);
        BuildFineBlockInfo(cmd);
        ParticleToGrid(cmd, packedFine: true);

        SetDropTransferParams(cmd, g2pCs, _kernelG2P);
        cmd.SetComputeFloatParam(g2pCs, "_DropSpeed", dropSpeed);
        cmd.DispatchCompute(g2pCs, _kernelG2P, _pGroupThreadsX, 1, 1);
        cmd.SetComputeBufferParam(g2pCs, _kernelCheckInterface, "_GridInfos", _fineBlockInfos);
        cmd.SetComputeBufferParam(g2pCs, _kernelCheckInterface, "_DropStats", _dropStats);
        cmd.SetComputeTextureParam(g2pCs, _kernelCheckInterface, "_GridPhaseR", _gridPhase);
        DispatchGrid(cmd, g2pCs, _kernelCheckInterface);

        SetDropTransferParams(cmd, advectionCs, _kernelAdvectParticles);
        cmd.SetComputeFloatParam(advectionCs, "_DeltaTime", DropDt);
        cmd.DispatchCompute(advectionCs, _kernelAdvectParticles, _pGroupThreadsX, 1, 1);
        PrepareParticleRendering(cmd);
        Graphics.ExecuteCommandBuffer(cmd);
        CommandBufferPool.Release(cmd);

        _dropStats.GetData(_stats);
        _blockLevels.GetData(_levels);
        CheckDropStep();
    }

    private void CheckDropStep()
    {
        _dropStep++;
        float error = math.asfloat(_stats[1]);
        float minY = math.asfloat(_stats[3]);
        float maxY = math.asfloat(_stats[4]);
        _maxVelocityError = Mathf.Max(_maxVelocityError, error);
        int fineBlocks = 0, promoted = 0, demoted = 0;
        for (int b = 0; b < _levels.Length; b++)
        {
            bool fine = _levels[b] == 0;
            if (fine) fineBlocks++;
            if (_dropStep == 1) continue;
            if (fine && _previousLevels[b] != 0) promoted++;
            if (!fine && _previousLevels[b] == 0) demoted++;
        }
        (_levels, _previousLevels) = (_previousLevels, _levels);
        _promoted += promoted;
        _demoted += demoted;
        if (_dropStep == 1)
        {
            _firstMinY = minY;
            _firstMaxY = maxY;
        }

        string Stats() => $"step {_dropStep}/{dropSteps} particles={_particleCount[0]} L0={fineBlocks} " +
            $"promoted={_promoted} demoted={_demoted} y=[{minY:F3}, {maxY:F3}] maxVelocityError={_maxVelocityError:E3} " +
            $"transferMiss={_stats[0]} RK2Miss={_stats[2]} interfaceMiss={_stats[6]}/{_stats[5]}";
        if (_stats[0] != 0 || _stats[2] != 0 || _stats[5] == 0 || _stats[6] != 0 ||
            error > dropSpeed * VelocityTolerance || !math.isfinite(minY) || !math.isfinite(maxY))
        {
            _dropRunning = false;
            Debug.LogError($"[Band3D drop] FAILED {Stats()}", this);
        }
        else if (_dropStep >= dropSteps)
        {
            _dropRunning = false;
            float distance = (_dropStep - 1) * DropDt * dropSpeed;
            // Fixed-point scatter error plus half a position quantisation interval per step.
            float tolerance = distance * VelocityTolerance + _dropStep * GridSpacing / 2046f;
            if (_promoted > 0 && _demoted > 0 && Mathf.Abs((_firstMinY - minY) - distance) <= tolerance &&
                Mathf.Abs((_firstMaxY - maxY) - distance) <= tolerance)
                Debug.Log($"[Band3D drop] PASS {Stats()} expectedTravel={distance:F3}", this);
            else
                Debug.LogError($"[Band3D drop] FAILED expected both block transitions and travel={distance:F3}. {Stats()}", this);
        }
        else if (_dropStep == 1 || promoted != 0 || demoted != 0 || _dropStep % 60 == 0)
        {
            Debug.Log($"[Band3D drop] {Stats()}", this);
        }
    }

    private void SetDropTransferParams(CommandBuffer cmd, ComputeShader cs, int kernel)
    {
        SetFineTransferParams(cmd, cs, kernel);
        cmd.SetComputeBufferParam(cs, kernel, "_DropStats", _dropStats);
    }

    private void SetFineTransferParams(CommandBuffer cmd, ComputeShader cs, int kernel)
    {
        SetParams(cmd, cs);
        cmd.SetComputeIntParam(cs, "_GridW", gridWidth);
        cmd.SetComputeIntParam(cs, "_BlockW", baseBlockWidth);
        BindParticles(cmd, cs, kernel);
        cmd.SetComputeBufferParam(cs, kernel, "_GridInfos", _fineBlockInfos);
        cmd.SetComputeBufferParam(cs, kernel, "_FineVelocity", _fineVelocity);
    }

    private void BindParticles(CommandBuffer cmd, ComputeShader cs, int kernel)
    {
        cmd.SetComputeBufferParam(cs, kernel, "_CounterR", _counterBuffer);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesW", _particles.Read);
    }

    private void DispatchGrid(CommandBuffer cmd, ComputeShader cs, int kernel) =>
        cmd.DispatchCompute(cs, kernel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);

    private bool ValidateSetup(RunMode mode)
    {
        // Edit-mode context menus can run before OnEnable has loaded the assets.
        if (!LoadShaderAssets()) return false;
        if (initCs == null || countingSortCs == null || NBCs == null || JFACs == null ||
            splatP2GCs == null || blockCs == null ||
            (mode != RunMode.Legacy && g2pCs == null) ||
            (mode != RunMode.Legacy && advectionCs == null) ||
            (mode == RunMode.Legacy && projectionCs == null))
        {
            Debug.LogError($"[Band3D] missing compute shader references in Resources/{ShaderAssetPath}", this);
            return false;
        }
        if (mode != RunMode.Drop && solver == null)
        {
            Debug.LogError("[Band3D] assign a MultiresMatrix3DGPU component for the one-shot solve", this);
            return false;
        }
        int interfaceY = splitY > 0 ? splitY : FineRes / 2;
        if (gridWidth <= 0 || baseBlockWidth < 8 || FineRes > 128 || !Mathf.IsPowerOfTwo(FineRes) ||
            (mode != RunMode.FixedSeries && (interfaceY < 4 || interfaceY > FineRes - 4)) ||
            particlePool <= 0 || particlePool > 65535 * 128 ||
            restLevel != 2 || !(band > 0 && band < 16))
        {
            Debug.LogError("[Band3D] invalid grid, split, L2 rest level, band, or particle capacity for the PF kernels", this);
            return false;
        }
        if (mode == RunMode.Drop && (particlePool <= 48L * FineRes * FineRes || band <= 3 ||
            !(dropSpeed > 0 && dropSpeed * DropDt <= 0.5f * GridSpacing) || dropSteps < 2 ||
            dropSteps * dropSpeed * DropDt >= (interfaceY - 4) * GridSpacing))
        {
            Debug.LogError("[Band3D drop] need a full particle band, band > 3, CFL <= 0.5, and room above the floor", this);
            return false;
        }
        return true;
    }

    private void SolvePressure()
    {
        // Read back block levels
        var levels = new int[Blocks];
        _blockLevels.GetData(levels);

        ConfigurePressureSolver();
        solver.externalBlockLevel = levels;
        solver.externalPhaseTex = _gridPhase.Data;
        solver.externalDivergenceTex = _gridDivergence.Data;
        solver.externalWater = null;
        solver.externalDivergence = null;
        solver.externalVelocity = null;
        solver.externalSinglePhase = false;
        solver.RunGpuBuildAndSolve();
    }

    private void ConfigurePressureSolver()
    {
        solver.gridWidth = gridWidth;
        solver.baseBlockWidth = baseBlockWidth;
        solver.pyramidLevels = pyramidLevels;
        solver.restLevel = restLevel;
        solver.fCycle = fCycle;
        solver.cycleMu = cycleMu;
        solver.omega = omega;
        solver.coarseIterations = coarseIterations;
        solver.sweepsLevel0 = sweeps;
        solver.sweepsCoarse = sweeps;
        solver.tolerance = tolerance;
        solver.maxIterations = maxIterations;
    }

    [ContextMenu("Run Fixed-Layout Projection Test")]
    public void RunProjectionTest()
    {
        if (!ValidateSetup(RunMode.Projection)) return;
        if (solver.solver == null || pyramidLevels < 3 || pyramidLevels > 8 ||
            (baseBlockWidth >> (pyramidLevels - 1)) == 0 ||
            gridWidth * (baseBlockWidth >> (pyramidLevels - 1)) > 8)
        {
            Debug.LogError("[Band3D projection] a solver shader and a valid pyramid with a coarsest grid of at most 8³ are required", this);
            return;
        }

        if (particlePool <= 48L * FineRes * FineRes || band <= 3f)
        {
            Debug.LogError("[Band3D projection] the P2G case needs a full particle band and band > 3", this);
            return;
        }

        ReleaseBuffers();
        Initialize(RunMode.Projection);
        _counterBuffer.GetData(_particleCount);
        if (_particleCount[0] != 48u * (uint)(FineRes * FineRes))
        {
            Debug.LogError($"[Band3D projection] unexpected P2G particle count: {_particleCount[0]}", this);
            ReleaseBuffers();
            return;
        }

        const float seedSpeed = 0.2f;
        var cmd = CommandBufferPool.Get("Band3D-ProjectionP2G");
        // Fixed layout and particles: seed velocity on particles, not faces,
        // so the bucket splat must produce a nonzero RHS even without gravity.
        BlockLevels(cmd, StencilHalo);
        BuildFineBlockInfo(cmd);
        SeedDownwardVelocity(cmd, seedSpeed);
        BuildLut(cmd);
        ParticleToGrid(cmd, packedFine: true);
        PrepareParticleRendering(cmd);
        Graphics.ExecuteCommandBuffer(cmd);
        CommandBufferPool.Release(cmd);
        var levels = new int[Blocks];
        _blockLevels.GetData(levels);
        if (System.Array.IndexOf(levels, 0) < 0 || System.Array.IndexOf(levels, 1) < 0 ||
            System.Array.IndexOf(levels, 2) < 0)
        {
            Debug.LogError("[Band3D projection] the fixed layout must contain L0, L1 and L2 blocks", this);
            return;
        }

        ConfigurePressureSolver();
        const float gravity = -9.81f;
        int cells = 0;
        foreach (int level in levels)
        {
            int width = baseBlockWidth >> level;
            cells += width * width * width;
        }
        _advectedGridFlux = new ComputeBuffer(3 * cells, 4 * sizeof(float));
        if (solver.RunProjectionProbe(levels, _gridPhase.Data, gravity * DropDt,
                _fineBlockInfos, _fineVelocity.Data, seedSpeed, splitY > 0 ? splitY : FineRes / 2,
                DropDt, _advectedGridFlux) && TransferProjectedVelocityToParticles(seedSpeed))
        {
            AdvectProjectedParticles();
        }
        else
        {
            _advectedGridFlux.Dispose();
            _advectedGridFlux = null;
        }
#if UNITY_EDITOR
        if (!Application.isPlaying) SceneView.RepaintAll();
#endif
    }

    private bool TransferProjectedVelocityToParticles(float seedSpeed)
    {
        var stats = new uint[4];
        using var buffer = new ComputeBuffer(stats.Length, sizeof(uint));
        buffer.SetData(stats);
        int kernel = g2pCs.FindKernel("ProjectedPIC");
        var cmd = CommandBufferPool.Get("Band3D-ProjectedPIC");
        SetFineTransferParams(cmd, g2pCs, kernel);
        cmd.SetComputeBufferParam(g2pCs, kernel, "_ProjectedPICStats", buffer);
        cmd.DispatchCompute(g2pCs, kernel, _pGroupThreadsX, 1, 1);
        PrepareParticleRendering(cmd);
        Graphics.ExecuteCommandBuffer(cmd);
        CommandBufferPool.Release(cmd);
        buffer.GetData(stats);

        // This flat test seeds only vertical flow. Gravity and pressure
        // should leave it nearly at rest, not at the original seed speed.
        float maxSpeed = math.asfloat(stats[3]);
        bool pass = stats[0] == _particleCount[0] && stats[1] == 0 && stats[2] == 0 &&
                    math.isfinite(maxSpeed) && maxSpeed <= 0.02f * seedSpeed;
        string result = $"[Band3D projected PIC] {(pass ? "PASS" : "FAILED")}: " +
            $"written={stats[0]}/{_particleCount[0]}, stencil misses={stats[1]}, nonfinite={stats[2]}, " +
            $"max particle speed {seedSpeed:E3} -> {maxSpeed:E3}";
        if (pass) Debug.Log(result, this);
        else Debug.LogError(result, this);
        return pass;
    }

    private void AdvectProjectedParticles()
    {
        var stats = new uint[5];
        using var buffer = new ComputeBuffer(stats.Length, sizeof(uint));
        buffer.SetData(stats);
        int kernel = advectionCs.FindKernel("AdvectProjectedParticles");
        var cmd = CommandBufferPool.Get("Band3D-ProjectedParticleAdvection");
        SetFineTransferParams(cmd, advectionCs, kernel);
        cmd.SetComputeFloatParam(advectionCs, "_DeltaTime", DropDt);
        cmd.SetComputeIntParam(advectionCs, "_AdvectionStatsOffset", 0);
        cmd.SetComputeBufferParam(advectionCs, kernel, "_ParticleAdvectionStats", buffer);
        cmd.DispatchCompute(advectionCs, kernel, _pGroupThreadsX, 1, 1);
        PrepareParticleRendering(cmd);
        Graphics.ExecuteCommandBuffer(cmd);
        CommandBufferPool.Release(cmd);
        buffer.GetData(stats);

        float maxTravel = math.asfloat(stats[3]);
        float maxPackedTravel = math.asfloat(stats[4]);
        bool pass = stats[0] == _particleCount[0] && stats[1] == 0 && stats[2] == 0 &&
                    math.isfinite(maxTravel) && math.isfinite(maxPackedTravel) &&
                    maxPackedTravel <= maxTravel + Mathf.Sqrt(3f) * GridSpacing / 1023f;
        string result = $"[Band3D particle advection] {(pass ? "PASS" : "FAILED")}: " +
            $"written={stats[0]}/{_particleCount[0]}, stencil misses={stats[1]}, nonfinite={stats[2]}, " +
            $"max RK2 travel={maxTravel:E3}, packed travel={maxPackedTravel:E3}";
        if (pass) Debug.Log(result, this);
        else Debug.LogError(result, this);
    }

    [ContextMenu("Run GPU Band + Solve (One-Shot)")]
    public void Run()
    {
        if (!ValidateSetup(RunMode.Legacy)) return;
        ReleaseBuffers();
        Initialize(RunMode.Legacy);
        var cmd = CommandBufferPool.Get("Band3D-Solve");
        BuildLut(cmd);
        RebuildInterface(cmd);
        ResampleParticles(cmd);
        ParticleToGrid(cmd, false);
        CalcDivergence(cmd);
        BlockLevels(cmd, 0);
        PrepareParticleRendering(cmd);
        Graphics.ExecuteCommandBuffer(cmd);
        CommandBufferPool.Release(cmd);
#if UNITY_EDITOR
        if (!Application.isPlaying) SceneView.RepaintAll();
#endif
        SolvePressure();
    }

    private void BlockLevels(CommandBuffer cmd, int stencilHalo)
    {
        int groups = DivRoundUp(Blocks, 64);
        cmd.SetComputeTextureParam(blockCs, _kernelLevelFromBand, "_SDF", _gridSDF);
        cmd.SetComputeBufferParam(blockCs, _kernelLevelFromBand, "_Levels", _bandLevels);
        cmd.SetComputeIntParam(blockCs, "_StencilHalo", stencilHalo);
        cmd.SetComputeIntParam(blockCs, "_BlockW", baseBlockWidth);
        cmd.SetComputeIntParam(blockCs, "_GridW", gridWidth);
        cmd.SetComputeFloatParam(blockCs, "_Band", band);
        cmd.SetComputeIntParam(blockCs, "_RestLevel", restLevel);
        cmd.DispatchCompute(blockCs, _kernelLevelFromBand, groups, 1, 1);

        cmd.SetComputeBufferParam(blockCs, _kernelRingLevels, "_LevelsR", _bandLevels);
        cmd.SetComputeBufferParam(blockCs, _kernelRingLevels, "_Levels", _blockLevels);
        cmd.SetComputeIntParam(blockCs, "_GridW", gridWidth);
        cmd.DispatchCompute(blockCs, _kernelRingLevels, groups, 1, 1);
    }

    private void BuildFineBlockInfo(CommandBuffer cmd)
    {
        cmd.SetComputeBufferParam(blockCs, _kernelFineBlockInfo, "_LevelsR", _blockLevels);
        cmd.SetComputeBufferParam(blockCs, _kernelFineBlockInfo, "_GridInfosW", _fineBlockInfos);
        cmd.DispatchCompute(blockCs, _kernelFineBlockInfo, 1, 1, 1);
    }

    private void CalcDivergence(CommandBuffer cmd)
    {
        var cs = projectionCs;
        SetParams(cmd, cs);
        cmd.SetComputeTextureParam(cs, _kernelDivergence, "_GridTypesR", _gridTypes);
        cmd.SetComputeTextureParam(cs, _kernelDivergence, "_VelocityR", _gridVelocity);
        cmd.SetComputeTextureParam(cs, _kernelDivergence, "_DivergenceW", _gridDivergence);
        cmd.DispatchCompute(cs, _kernelDivergence, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);
    }

    // ---------------------------------------------------- copied PF stages
    private void BuildLut(CommandBuffer cmd)
    {
        var cs = countingSortCs;
        SetParams(cmd, cs);

        cmd.SetComputeBufferParam(cs, _kernelClearGrid, "_ParticlesRangeW", _gridParticleRange.Read);
        cmd.SetComputeTextureParam(cs, _kernelClearGrid, "_PressureW", _gridDivergence);
        cmd.DispatchCompute(cs, _kernelClearGrid, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);

        cmd.SetComputeBufferParam(cs, _kernelClearScanFlagsSort, "_PartitionScanDescriptors", _scanFlags);
        cmd.DispatchCompute(cs, _kernelClearScanFlagsSort, DivRoundUp(NumGrids / 512 + 2, 128), 1, 1);

        int countingGroups = DivRoundUp(particlePool, 128 * 8);
        cmd.SetComputeBufferParam(cs, _kernelCounting, "_CounterR", _counterBuffer);
        cmd.SetComputeBufferParam(cs, _kernelCounting, "_ParticlesR", _particles.Read);
        cmd.SetComputeBufferParam(cs, _kernelCounting, "_ParticlesRangeW", _gridParticleRange.Read);
        cmd.SetComputeBufferParam(cs, _kernelCounting, "_ParticlesHashW", _particleHash.Read);
        cmd.SetComputeBufferParam(cs, _kernelCounting, "_ParticlesIDW", _particleID.Write);
        cmd.DispatchCompute(cs, _kernelCounting, countingGroups, 1, 1);

        cmd.SetComputeBufferParam(cs, _kernelScanRange, "_ParticlesRangeW", _gridParticleRange.Read);
        cmd.SetComputeBufferParam(cs, _kernelScanRange, "_PartitionScanDescriptors", _scanFlags);
        cmd.DispatchCompute(cs, _kernelScanRange, DivRoundUp(NumGrids, 512), 1, 1);

        cmd.SetComputeBufferParam(cs, _kernelRearrange, "_CounterR", _counterBuffer);
        cmd.SetComputeBufferParam(cs, _kernelRearrange, "_ParticlesIDR", _particleID.Write);
        cmd.SetComputeBufferParam(cs, _kernelRearrange, "_ParticlesHashR", _particleHash.Read);
        cmd.SetComputeBufferParam(cs, _kernelRearrange, "_ParticlesRangeR", _gridParticleRange.Read);
        cmd.SetComputeBufferParam(cs, _kernelRearrange, "_ParticlesR", _particles.Read);
        cmd.SetComputeBufferParam(cs, _kernelRearrange, "_ParticlesW", _particles.Write);
        cmd.DispatchCompute(cs, _kernelRearrange, countingGroups, 1, 1);
        _particles.Swap();
        _particleID.Swap();
    }

    private void RebuildInterface(CommandBuffer cmd)
    {
        var cs = NBCs;
        SetParams(cmd, cs);

        cmd.SetComputeBufferParam(cs, _kernelClassifyPhase, "_ParticlesRangeR", _gridParticleRange.Read);
        cmd.SetComputeBufferParam(cs, _kernelClassifyPhase, "_ParticlesR", _particles.Read);
        cmd.SetComputeTextureParam(cs, _kernelClassifyPhase, "_GridSDFR", _gridSDF);
        cmd.SetComputeTextureParam(cs, _kernelClassifyPhase, "_GridPhaseW", _gridPhase);
        cmd.DispatchCompute(cs, _kernelClassifyPhase, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);

        cmd.SetComputeTextureParam(cs, _kernelSetGridType, "_GridPhaseR", _gridPhase);
        cmd.SetComputeTextureParam(cs, _kernelSetGridType, "_GridTypesW", _gridTypes);
        cmd.SetComputeTextureParam(cs, _kernelSetGridType, "_GridCoefficientW", _gridCoefficient);
        cmd.DispatchCompute(cs, _kernelSetGridType, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);

        cmd.SetComputeTextureParam(cs, _kernelSetGridLevel, "_GridTypesR", _gridTypes);
        cmd.SetComputeTextureParam(cs, _kernelSetGridLevel, "_GridPhaseR", _gridPhase);
        cmd.SetComputeTextureParam(cs, _kernelSetGridLevel, "_GridSDFW", _gridSDF);
        cmd.DispatchCompute(cs, _kernelSetGridLevel, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);

        RebuildDistance(cmd);
    }

    private void RebuildDistance(CommandBuffer cmd)
    {
        var cs = JFACs;
        SetParams(cmd, cs);
        cmd.SetComputeTextureParam(cs, _kernelInitSeeds, "_GridSDFR", _gridSDF);
        cmd.SetComputeTextureParam(cs, _kernelInitSeeds, "_SeedBufferW", _gridSeed.Read);
        cmd.DispatchCompute(cs, _kernelInitSeeds, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);

        int stepSize = 8;
        while (stepSize > 0)
        {
            cmd.SetComputeIntParam(cs, "_StepSize", stepSize);
            cmd.SetComputeTextureParam(cs, _kernelJFA6Pass, "_SeedBufferR", _gridSeed.Read);
            cmd.SetComputeTextureParam(cs, _kernelJFA6Pass, "_SeedBufferW", _gridSeed.Write);
            cmd.DispatchCompute(cs, _kernelJFA6Pass, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);
            _gridSeed.Swap();
            stepSize >>= 1;
        }

        cmd.SetComputeTextureParam(cs, _kernelFinalDistance, "_SeedBufferR", _gridSeed.Read);
        cmd.SetComputeTextureParam(cs, _kernelFinalDistance, "_GridSDFW", _gridSDF);
        cmd.DispatchCompute(cs, _kernelFinalDistance, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);

    }

    private void ClearResampleCounter(CommandBuffer cmd)
    {
        var cs = NBCs;
        SetParams(cmd, cs);

        cmd.SetComputeBufferParam(cs, _kernelClearScanFlags, "_CounterW", _counterBuffer);
        cmd.SetComputeBufferParam(cs, _kernelClearScanFlags, "_PartitionScanDescriptors", _scanFlags);
        cmd.DispatchCompute(cs, _kernelClearScanFlags, DivRoundUp(NumGrids / 512 + 2, 128), 1, 1);

    }

    private void ResampleParticles(CommandBuffer cmd)
    {
        var cs = NBCs;
        ClearResampleCounter(cmd);
        cmd.SetComputeTextureParam(cs, _kernelParticlesCounter, "_GridSDFR", _gridSDF);
        cmd.SetComputeBufferParam(cs, _kernelParticlesCounter, "_ParticlesRangeR", _gridParticleRange.Read);
        cmd.SetComputeBufferParam(cs, _kernelParticlesCounter, "_PartitionScanDescriptors", _scanFlags);
        cmd.SetComputeBufferParam(cs, _kernelParticlesCounter, "_CounterW", _counterBuffer);
        cmd.SetComputeBufferParam(cs, _kernelParticlesCounter, "_ParticlesIDW", _particleID.Read);
        cmd.SetComputeBufferParam(cs, _kernelParticlesCounter, "_ParticlesRangeW", _gridParticleRange.Write);
        cmd.DispatchCompute(cs, _kernelParticlesCounter, DivRoundUp(NumGrids, 512), 1, 1);
        _gridParticleRange.Swap();

        SpawnParticles(cmd);
    }

    private void SpawnParticles(CommandBuffer cmd)
    {
        var cs = NBCs;
        cmd.SetComputeTextureParam(cs, _kernelResampleParticles, "_VelocityR", _gridVelocity);
        cmd.SetComputeTextureParam(cs, _kernelResampleParticles, "_GridPhaseR", _gridPhase);
        cmd.SetComputeBufferParam(cs, _kernelResampleParticles, "_ParticlesRangeR", _gridParticleRange.Read);
        cmd.SetComputeBufferParam(cs, _kernelResampleParticles, "_ParticlesIDR", _particleID.Read);
        cmd.SetComputeBufferParam(cs, _kernelResampleParticles, "_ParticlesR", _particles.Read);
        cmd.SetComputeBufferParam(cs, _kernelResampleParticles, "_ParticlesW", _particles.Write);
        cmd.DispatchCompute(cs, _kernelResampleParticles, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);
        _particles.Swap();
    }

    private void ParticleToGrid(CommandBuffer cmd, bool packedFine)
    {
        var cs = splatP2GCs;
        SetParams(cmd, cs);
        cmd.SetComputeIntParam(cs, "_PermuteCells", 1);

        cmd.SetComputeBufferParam(cs, _kernelBlockRange, "_ParticlesRangeR", _gridParticleRange.Read);
        cmd.SetComputeBufferParam(cs, _kernelBlockRange, "_BlockParticleRangeW", _blockParticleRange);
        cmd.DispatchCompute(cs, _kernelBlockRange, _blockParticleRange.Size, 1, 1);

        cmd.SetComputeBufferParam(cs, _kernelClearGridWeight, "_WeightsSumW", _gridWeightsTemp);
        cmd.DispatchCompute(cs, _kernelClearGridWeight, NumGrids / 256, 1, 1);

        int kernel = packedFine ? _kernelFullStencil : _kernelSplatP2GBucket;
        cmd.SetComputeBufferParam(cs, kernel, "_BlockParticleRangeR", _blockParticleRange);
        cmd.SetComputeBufferParam(cs, kernel, "_ParticlesRangeR", _gridParticleRange.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_Particles", _particles.Read);
        cmd.SetComputeBufferParam(cs, kernel, "_WeightsSumW", _gridWeightsTemp);
        if (!packedFine) cmd.SetComputeTextureParam(cs, kernel, "_GridSDFR", _gridSDF);
        DispatchGrid(cmd, cs, kernel);

        if (packedFine)
        {
            cmd.SetComputeIntParam(cs, "_GridW", gridWidth);
            cmd.SetComputeIntParam(cs, "_BlockW", baseBlockWidth);
            cmd.SetComputeBufferParam(cs, _kernelNormalizeFine, "_WeightsSumR", _gridWeightsTemp);
            cmd.SetComputeBufferParam(cs, _kernelNormalizeFine, "_GridInfos", _fineBlockInfos);
            cmd.SetComputeBufferParam(cs, _kernelNormalizeFine, "_FineVelocityW", _fineVelocity);
            if (_fixedCoverage != null) cmd.SetComputeBufferParam(cs, _kernelNormalizeFine, "_FineCoverageW", _fixedCoverage);
            DispatchGrid(cmd, cs, _kernelNormalizeFine);
            return;
        }

        cmd.SetComputeBufferParam(cs, _kernelSplatP2GDensityBucket, "_BlockParticleRangeR", _blockParticleRange);
        cmd.SetComputeBufferParam(cs, _kernelSplatP2GDensityBucket, "_ParticlesRangeR", _gridParticleRange.Read);
        cmd.SetComputeBufferParam(cs, _kernelSplatP2GDensityBucket, "_Particles", _particles.Read);
        cmd.SetComputeBufferParam(cs, _kernelSplatP2GDensityBucket, "_WeightsSumW", _gridWeightsTemp);
        cmd.SetComputeTextureParam(cs, _kernelSplatP2GDensityBucket, "_GridSDFR", _gridSDF);
        cmd.DispatchCompute(cs, _kernelSplatP2GDensityBucket, GridSize.x / 8, GridSize.y / 8, GridSize.z / 8);

        cmd.SetComputeBufferParam(cs, _kernelNormalize, "_WeightsSumR", _gridWeightsTemp);
        cmd.SetComputeTextureParam(cs, _kernelNormalize, "_VelocityOldW", _gridOldVelocity);
        cmd.SetComputeTextureParam(cs, _kernelNormalize, "_GridSDFR", _gridSDF);
        cmd.DispatchCompute(cs, _kernelNormalize, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);

        cmd.SetComputeVectorParam(cs, "_MouseForceParameter", new float4(0, 0, 0, 1));
        cmd.SetComputeVectorParam(cs, "_Gravity", new Vector4(0f, -9f, 0f, 0f));
        cmd.SetComputeFloatParam(cs, "_MaxVelocity", 50f);
        cmd.SetComputeTextureParam(cs, _kernelSplatForce, "_GridTypesR", _gridTypes);
        cmd.SetComputeTextureParam(cs, _kernelSplatForce, "_VelocityOldR", _gridOldVelocity);
        cmd.SetComputeTextureParam(cs, _kernelSplatForce, "_VelocityW", _gridVelocity);
        cmd.DispatchCompute(cs, _kernelSplatForce, _gGroupThreads.x, _gGroupThreads.y, _gGroupThreads.z);
    }

    private void SetParams(CommandBuffer cmd, ComputeShader cs)
    {
        cmd.SetComputeVectorParam(cs, "_GridMin", new Vector3(0, 0, 0));
        cmd.SetComputeVectorParam(cs, "_GridSize", new Vector3(GridSize.x, GridSize.y, GridSize.z));
        cmd.SetComputeIntParam(cs, "_NumParticles", particlePool);
        cmd.SetComputeIntParam(cs, "_NumCells", NumGrids);
        cmd.SetComputeFloatParam(cs, "_CellSize", GridSpacing);
        cmd.SetComputeFloatParam(cs, "_InvCellSize", 1f / GridSpacing);
        cmd.SetComputeFloatParam(cs, "_DeltaTime", 1f / 60f);
        cmd.SetComputeIntParam(cs, "_NumPartitions", DivRoundUp(NumGrids, 512));
    }

    private static int DivRoundUp(int x, int y) => (x + y - 1) / y;

    private void OnDisable() => ReleaseBuffers();
    private void OnDestroy() => ReleaseBuffers();

    // Both hooks can fire (and OnDisable runs in edit mode too); Dispose is
    // idempotent on the GPUUtil wrappers.
    private void ReleaseBuffers()
    {
        // EndFixedLayoutSeries();
#if UNITY_EDITOR
        EditorApplication.update -= StepEditorPreview;
#endif
        RenderPipelineManager.beginCameraRendering -= DrawParticlePreview;
        _renderArgs?.Dispose();
        _renderArgs = null;
        _particleRendering.Dispose();
        if (_particleMaterial != null)
        {
            if (Application.isPlaying) Destroy(_particleMaterial);
            else DestroyImmediate(_particleMaterial);
        }
        _particleMaterial = null;
        _renderProperties = null;

        _particles.Dispose();
        _particleID.Dispose();
        _particleHash.Dispose();
        _gridParticleRange.Dispose();
        _blockParticleRange.Dispose();
        _scanFlags.Dispose();
        _gridWeightsTemp.Dispose();
        _gridTypes.Dispose();
        _gridVelocity.Dispose();
        _gridOldVelocity.Dispose();
        _gridSDF.Dispose();
        _gridPhase.Dispose();
        _gridDivergence.Dispose();
        _gridSeed.Dispose();
        _counterBuffer?.Dispose();
        _counterBuffer = null;
        _blockLevels?.Dispose();
        _blockLevels = null;
        _gridCoefficient.Dispose();
        _fineVelocity.Dispose();
        _advectedGridFlux?.Dispose();
        _advectedGridFlux = null;
        _bandLevels?.Dispose();
        _bandLevels = null;
        _fineBlockInfos?.Dispose();
        _fineBlockInfos = null;
        _dropStats?.Dispose();
        _dropStats = null;
        _dropRunning = false;
    }
}
