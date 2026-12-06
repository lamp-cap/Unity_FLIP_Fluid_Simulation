using System;
using System.Collections.Generic;
using System.Text;
using Unity.Mathematics;
using UnityEditor;
using UnityEngine;
using Random = Unity.Mathematics.Random;
using Stopwatch = System.Diagnostics.Stopwatch;

[CustomEditor(typeof(MultiresMatrix3DGPU))]
public class MultiresMatrix3DGPUEditor : Editor
{
    public override void OnInspectorGUI()
    {
        DrawDefaultInspector();
        var t = (MultiresMatrix3DGPU)target;
        if (GUILayout.Button("Run GPU Solve"))
            t.RunGpuBuildAndSolve();
        if (GUILayout.Button("Release Buffers"))
            t.ReleaseBuffers();
    }
}

// GPU port of the synthetic 3D MSBG block solve (MultiresMatrix3DTest): the
// block system is 8x8x8 blocks with a noisy interface surface; the
// coefficients, info pyramid and right-hand side are built on the CPU with the
// same validated rules, uploaded once, and the V/F cycle + MGPCG run on the
// compute shader. The true residual is read back every iteration.
//
// The compute shader owns the solver kernels; this class only orchestrates the
// dispatches and the PCG recurrence.
public partial class MultiresMatrix3DGPU : MonoBehaviour
{
    [Header("Compute shader")]
    public ComputeShader solver;
    // Packed red/black level-0/1 smoothers live in their own shader
    // (MultiresMatrix3DGPU_Packed.compute); kernels are bound per shader.
    public ComputeShader packedSolver;

    [Header("Synthetic block system")]
    // Matches the production MSBG layout: level-0 blocks are 16^3, the block
    // levels are 16/8/4 cells, and from MG level 3 up every block has the same
    // width (16 >> 3 = 2), i.e. a uniform grid where the block table is not
    // needed. The block path below still runs those levels through the same
    // kernels; the uniform fast path is a later substitution.
    public int gridWidth = 8;
    public int baseBlockWidth = 16;
    public int pyramidLevels = 5;
    public int restLevel = 2;
    public float surfaceMid = 72f;
    public float amp1 = 2.4f, len1 = 41f, phase1 = 0.7f;
    public float amp2 = 1.6f, len2 = 29f, phase2 = 2.1f;
    public bool phaseMobility = true;

    [Header("External adaptive layout (optional)")]
    // When set, replaces the synthetic wavy-surface block layout: one level
    // per block, x-fastest. Every entry must be >= 0 (released blocks are a
    // later milestone); the caller owns the levels.
    public int[] externalBlockLevel;
    // When set (length fineRes^3, cell-centred, x-fastest), replaces the
    // synthetic velocity noise that feeds the divergence RHS.
    [HideInInspector] public float3[] externalVelocity;
    // Two-phase initialisation: when set (length fineRes^3, x-fastest,
    // index = x + fine*(y + fine*z)), the water/air mask is sampled at each
    // block cell's centre instead of the synthetic wavy SurfaceY split.
    // true = water (rho 1000), false = air (rho 1), matching FaceMobility.
    [HideInInspector] public bool[] externalWater;
    // Two-phase GPU front end: per-fine-cell divergence (x-fastest, fine^3).
    // When set, it replaces the velocity-derived RHS: b_cell = div * h^3.
    [HideInInspector] public float[] externalDivergence;
    // Fully-GPU build: phase (RInt) and divergence (RFloat) textures straight
    // from the P2G front end. When both are set, the level-0 coefficients,
    // the pyramid restriction and the RHS all run as compute kernels and the
    // CPU builder only produces the block/cell layout.
    [HideInInspector] public Texture externalPhaseTex;
    [HideInInspector] public Texture externalDivergenceTex;
    private bool _projectionProbe;
    private bool GpuBuild => externalPhaseTex != null && (_projectionProbe || externalDivergenceTex != null);
    // Single-phase test: every cell is water (face mobility 1) instead of
    // the synthetic water/air split.
    public bool externalSinglePhase;

    [Header("Solver")]
    // All-Neumann: the constant vector is in A's nullspace. Float drift in
    // A*x re-injects it into r; subtracting r's mean before each V-cycle keeps
    // it out of rz/beta once the non-constant part has converged.
    public bool projectResidualMean = true;
    public float omega = 1f;
    // Coarse-level CG iterations (uniform loop bound in CoarseSolve).
    [Range(0, 128)] public int coarseIterations = 64;
    public int sweepsLevel0 = 3;
    public int sweepsCoarse = 3;
    public int cycleMu = 1;
    public bool fCycle = false;
    public float tolerance = 1e-4f;
    public int maxIterations = 30;
    public int velocityNoiseCells = 8;
    public int rhsSeed = 1234567;

    [Header("Readback")]
    public bool logEachIteration = true;
    public bool dumpFinalResidualStats = true;

    [Header("Packed block-level smoothers (MGPCG_Packed style)")]
    public bool usePackedLevel0 = true;
    public bool usePackedLevel1 = true;

    private int _fineRes;
    private int _top;
    private int[] _blockLevel;
    private int2[][] _infos;
    private float4[][] _coefs;
    private int[] _cells;
    private int _n0;
    private int _mixedFaces;

    private ComputeBuffer[] _infoBufs, _coefBufs, _xBufs, _bBufs;
    private ComputeBuffer _rhs, _sol, _solTmp, _r, _p, _pTmp, _ap, _partials;
    private ComputeBuffer _ones; // all-ones vector for the residual mean
    private ComputeBuffer _coefMismatch; // L0 code classification failures
    private float[] _partialHost;
    private int _dotGroups;

    private int _kSmooth, _kRestrict, _kProlongate, _kCoarse, _kMatVec, _kResidual
              , _kDot, _kCopy, _kZero, _kAxpy;
    private int _kBuildBaseCoef, _kRestrictCoef, _kBuildRhs;

    private sealed class PackedLevel
    {
        public int level;
        public int slots;
        public int wordsPerBlock; // 512 for 16^3, 64 for 8^3
        public int chunks;        // 8 for 16^3, 1 for 8^3
        public int W;
        public int[] slotOfBlock, blockOfSlot, cellBaseOfSlot;
        public ComputeBuffer slotOfBlockBuf, blockOfSlotBuf, cellBaseOfSlotBuf;
        public ComputeBuffer redP, blackP, B, C;
        public int kClear, kPackP, kPackB, kPackC, kUnpack, kRed, kBlack;
        public bool ready;
    }
    private PackedLevel[] _packed;

    // ---------------------------------------------------------------- helpers
    private int Width(int level) => baseBlockWidth >> level;
    private bool InDomain(int bx, int by, int bz) =>
        bx >= 0 && by >= 0 && bz >= 0 && bx < gridWidth && by < gridWidth && bz < gridWidth;
    private int BlockIndex(int bx, int by, int bz) => bx + gridWidth * (by + gridWidth * bz);
    private static int I3(int x, int y, int z, int w) => x + w * (y + w * z);
    private static float FaceComp(float4 c, int axis) =>
        axis == 0 ? c.y : axis == 1 ? c.z : c.w;

    private static long Now() => Stopwatch.GetTimestamp();
    private static double Ms(long t0) =>
        1000.0 * (Stopwatch.GetTimestamp() - t0) / Stopwatch.Frequency;

    // -------------------------------------------------------------- run entry
    [ContextMenu("Run GPU Solve")]
    public void RunGpuBuildAndSolve()
    {
        var log = new StringBuilder(16 << 10);
        if (!PrepareSolve(log)) return;

        long tSolve = Now();
        int used = Solve(log);
        double solveMs = Ms(tSolve);
        log.AppendLine($"[GPU3D] solve {solveMs:F1} ms, {used} iters, " +
                       $"{solveMs / Math.Max(1, used):F2} ms/iter");

        if (dumpFinalResidualStats)
        {
            var host = new float[_n0];
            _r.GetData(host);
            double sum = 0;
            float max = 0;
            for (int i = 0; i < host.Length; i++)
            {
                sum += (double)host[i] * host[i];
                max = Mathf.Max(max, Mathf.Abs(host[i]));
            }
            log.AppendLine($"[GPU3D] final residual field: |r|={Math.Sqrt(sum):E3}, max|r|={max:E3}");
        }

        Debug.Log(log.ToString(), this);
    }

    private bool PrepareSolve(StringBuilder log)
    {
        if (solver == null)
        {
            Debug.LogError("[GPU3D] assign the compute shader", this);
            return false;
        }

        ReleaseBuffers();
        long tSetup = Now();
        BuildSystem();
        int coarseG = gridWidth * Width(_top);
        if (coarseG > 8)
        {
            Debug.LogError($"[GPU3D] coarsest grid {coarseG}^3 exceeds the 8^3 single-group limit; " +
                           "increase pyramidLevels so the top block width is 1");
            return false;
        }
        BuildRightHandSide();
        double setupMs = Ms(tSetup);

        AllocateBuffers();
        FindKernels();
        solver.SetInt("_GridW", gridWidth);
        solver.SetInt("_BaseWidth", baseBlockWidth);
        solver.SetInt("_TopLevel", _top);
        solver.SetFloat("_Omega", omega);
        solver.SetInt("_CoarseIters", Mathf.Clamp(coarseIterations, 0, 128));
        solver.SetInt("_N", _n0);
        if (packedSolver != null)
        {
            // The packed kernels read the same block grid / widths and fall
            // back to the cell buffers for cross-level neighbours.
            packedSolver.SetInt("_GridW", gridWidth);
            packedSolver.SetInt("_BaseWidth", baseBlockWidth);
            // Level-0 face-coefficient code table (same FaceMobility the CPU
            // builder uses): 0, ww, aa, wa, then the 2/3 cross-level scalings.
            float Mob(bool a, bool b) => 2000f / ((a ? 1000f : 1f) + (b ? 1000f : 1f));
            float ww = Mob(true, true), aa = Mob(false, false), wa = Mob(true, false);
            packedSolver.SetVector("_CoefLutA", new Vector4(0f, ww, aa, wa));
            packedSolver.SetVector("_CoefLutB", new Vector4(2f / 3f * ww, 2f / 3f * aa, 2f / 3f * wa, 0f));
        }
        // Coefficients and RHS straight from the front-end textures; must run
        // before the packed coefficient codes are built.
        if (GpuBuild)
        {
            RunGpuCoefficients();
            if (!_projectionProbe) RunGpuTextureRhs();
        }
        for (int p = 0; p < 2; p++)
            if (PackedEnabled(p) && _packed != null && _packed[p] != null && _packed[p].ready)
                PackPackedCoefficients(_packed[p]);

        int blockLevels0 = 0, blockLevels1 = 0, blockLevels2 = 0;
        foreach (int l in _blockLevel)
        {
            if (l == 0) blockLevels0++;
            else if (l == 1) blockLevels1++;
            else blockLevels2++;
        }
        log.AppendLine($"[GPU3D] grid={gridWidth}^3 blocks, base={baseBlockWidth}, fine={_fineRes}^3, " +
                       $"pyramidLevels={pyramidLevels}");
        log.AppendLine($"[GPU3D] block levels L0={blockLevels0} L1={blockLevels1} L2={blockLevels2}, " +
                       $"base cells={_cells[0]} total={TotalCells()}" +
                       (GpuBuild ? "" : $", mixed cross-level patches={_mixedFaces}"));
        log.AppendLine($"[GPU3D] setup {setupMs:F1} ms, cycle={(_projectionProbe ? "V" : fCycle ? "F" : cycleMu <= 1 ? "V" : "mu" + cycleMu)} " +
                       $"sweeps={sweepsLevel0}/{sweepsCoarse} omega={omega:F2} " +
                       $"coarseIters={coarseIterations} " +
                       $"packedL0={(PackedEnabled(0) && _packed?[0]?.ready == true ? "on" : "off")} " +
                       $"packedL1={(PackedEnabled(1) && _packed?[1]?.ready == true ? "on" : "off")} " +
                       $"build={(_projectionProbe ? "gpu-face-flux" : GpuBuild ? "gpu-textures" : "cpu")}");
        return true;
    }

    // Export the last case's projected field for particles and advect the
    // grid into separate storage using the same base layout.
    internal bool RunProjectionProbe(int[] levels, Texture phase, float gravityStep,
        ComputeBuffer fineBlockInfos, GraphicsBuffer p2gVelocity, float seedSpeed, int interfaceY,
        float dt, ComputeBuffer advectedFlux)
    {
        var log = new StringBuilder(8 << 10);
        var previousLevels = externalBlockLevel;
        var previousPhase = externalPhaseTex;
        externalBlockLevel = levels;
        externalPhaseTex = phase;
        _projectionProbe = true;
        try
        {
            if (!PrepareSolve(log)) return false;
            using var faceFlux = new ComputeBuffer(3 * _n0, 4 * sizeof(float));
            using var stats = new ComputeBuffer(_n0, 4 * sizeof(float));
            using var velocityL1 = new ComputeBuffer(_cells[1], 3 * sizeof(float));
            using var velocityL2 = new ComputeBuffer(_cells[2], 3 * sizeof(float));
            var host = new float4[_n0];
            var residual = new float[_n0];
            int init = solver.FindKernel("InitFaceFlux");
            int initP2G = solver.FindKernel("BuildFaceFluxFromVelocity");
            solver.SetBuffer(initP2G, "_Info", _infoBufs[0]);
            solver.SetBuffer(initP2G, "_FineBlockInfos", fineBlockInfos);
            solver.SetBuffer(initP2G, "_FineVelocity", p2gVelocity);
            solver.SetBuffer(initP2G, "_FaceFlux", faceFlux);
            int measure = solver.FindKernel("MeasureFaceFlux");
            int apply = solver.FindKernel("ApplyPressureToFlux");
            solver.SetBuffer(init, "_Info", _infoBufs[0]);
            solver.SetBuffer(init, "_FaceFlux", faceFlux);
            solver.SetBuffer(measure, "_Info", _infoBufs[0]);
            solver.SetBuffer(measure, "_FaceFluxR", faceFlux);
            solver.SetBuffer(measure, "_FluxStats", stats);
            solver.SetTexture(measure, "_PhaseR", phase);
            solver.SetBuffer(apply, "_Info", _infoBufs[0]);
            solver.SetBuffer(apply, "_Coef", _coefBufs[0]);
            solver.SetBuffer(apply, "_FaceFlux", faceFlux);

            (double l2, double sum, float max, float speed, float crossSpeed, int mixedFaces, bool finite)
                Measure(ComputeBuffer net)
            {
                solver.SetBuffer(measure, "_Out", net);
                solver.Dispatch(measure, Blocks, 1, 1);
                stats.GetData(host);
                double sumSq = 0, sum = 0;
                float max = 0, speed = 0, crossSpeed = 0;
                int mixed = 0;
                for (int i = 0; i < host.Length; i++)
                {
                    var v = host[i];
                    if (!math.all(math.isfinite(v))) return (double.NaN, double.NaN, 0, 0, 0, mixed, false);
                    sum += v.x;
                    sumSq += (double)v.x * v.x;
                    max = math.max(max, math.abs(v.x));
                    speed = math.max(speed, v.y);
                    crossSpeed = math.max(crossSpeed, v.z);
                    mixed += (int)v.w;
                }
                return (Math.Sqrt(sumSq), sum, max, speed, crossSpeed, mixed, true);
            }

            // Probe signed flux on one well-covered unit MAC face in each phase.
            // At the sparse band edge, independently quantised momentum and
            // weights can make the global peak a poor constant-field check.
            var sample = new float4[1];
            float ReadBandFace(int y)
            {
                int x = _fineRes / 2, z = x;
                int2 info = _infos[0][BlockIndex(x / baseBlockWidth, y / baseBlockWidth, z / baseBlockWidth)];
                if (info.x != 0) return float.NaN;
                int cell = info.y + I3(x % baseBlockWidth, y % baseBlockWidth, z % baseBlockWidth, baseBlockWidth);
                faceFlux.GetData(sample, 0, 3 * cell + 1, 1);
                return sample[0].x;
            }

            bool passed = true;
            string[] cases = { "zero RHS", "hydrostatic", "perturbed", "P2G", "P2G + gravity" };
            for (int test = 0; test < cases.Length; test++)
            {
                string label = cases[test];
                bool useP2G = test >= 3;
                bool addGravity = test == 1 || test == 4;
                solver.SetInt("_ProjectionCase", test);
                solver.SetFloat("_GravityStep", addGravity ? gravityStep : 0f);
                solver.Dispatch(useP2G ? initP2G : init, Blocks, 1, 1);
                var before = Measure(_bBufs[0]);
                if (!before.finite || before.mixedFaces != 0)
                {
                    log.AppendLine($"[Band3D projection] FAILED {label}: finite={before.finite}, mixed coarse/fine subfaces={before.mixedFaces}");
                    passed = false;
                    break;
                }

                bool transferOk = true;
                if (useP2G)
                {
                    float waterFlux = ReadBandFace(interfaceY - 1);
                    float airFlux = ReadBandFace(interfaceY + 1);
                    float expectedFlux = -seedSpeed + (addGravity ? gravityStep : 0f);
                    float transferTolerance = 0.02f * seedSpeed;
                    transferOk = Mathf.Abs(waterFlux - expectedFlux) <= transferTolerance &&
                                 Mathf.Abs(airFlux - expectedFlux) <= transferTolerance;
                    log.AppendLine($"[Band3D projection] {label} input: water/air face flux {waterFlux:E3}/{airFlux:E3}, expected {expectedFlux:E3}");
                }
                else log.AppendLine($"[Band3D projection] {label}");
                CopyMeanFreeRhs();
                int iters = Solve(log);
                // Recompute the true solver residual even on the early-exit path.
                DispatchResidual(_sol, _rhs, _r);
                _r.GetData(residual);
                solver.SetBuffer(apply, "_Pressure", _sol);
                solver.Dispatch(apply, Blocks, 1, 1);
                var after = Measure(_ap);
                // The raw face flux residual includes the mean removed from b.
                double residualSq = 0;
                float maxMismatch = 0;
                float mean = (float)(before.sum / _n0);
                for (int i = 0; i < host.Length; i++)
                {
                    residualSq += (double)residual[i] * residual[i];
                    maxMismatch = math.max(maxMismatch, math.abs(host[i].x - (residual[i] + mean)));
                }
                double rel = before.l2 > 0 ? after.l2 / before.l2 : after.l2;
                double inputScale = Math.Max(1, before.l2);
                bool ok = after.finite && !double.IsNaN(residualSq) &&
                    Math.Abs(before.sum) / inputScale <= 1e-4 && Math.Abs(after.sum) / inputScale <= 1e-4 &&
                    maxMismatch <= 2e-4 * Math.Max(1, before.max) && rel <= Math.Max(2 * tolerance, 1e-4) &&
                    (test == 0 ? iters == 0 && after.speed == 0 : before.l2 > 0 && iters > 0) &&
                    (useP2G || test == 0 || before.crossSpeed > 0) &&
                    (test != 1 || after.speed <= 0.02f * Mathf.Abs(gravityStep)) && transferOk;
                passed &= ok;
                log.AppendLine($"[Band3D projection] {(ok ? "PASS" : "FAILED")} {label}: " +
                    $"|flux|₂ {before.l2:E3} -> {after.l2:E3} (rel {rel:E3}), " +
                    $"max|flux| {before.max:E3} -> {after.max:E3}, sum {before.sum:E3} -> {after.sum:E3}, " +
                    $"max face speed {before.speed:E3} -> {after.speed:E3}, coarse/fine speed {before.crossSpeed:E3} -> {after.crossSpeed:E3}, " +
                    $"|b-Ap|₂ {Math.Sqrt(residualSq):E3}, max flux/residual mismatch {maxMismatch:E3}, mixed subfaces={before.mixedFaces}, iters={iters}");
                if (ok && (test == 2 || test == cases.Length - 1))
                {
                    AdvectGrid(faceFlux, velocityL1, velocityL2, advectedFlux, stats, dt);
                    stats.GetData(host);
                    float maxChange = 0, maxSpeed = 0;
                    int seam01 = 0, seam12 = 0, invalid = 0;
                    foreach (float4 cell in host)
                    {
                        maxChange = math.max(maxChange, cell.x);
                        maxSpeed = math.max(maxSpeed, cell.y);
                        if (((uint)cell.z & 1) != 0) seam01++;
                        if (((uint)cell.z & 2) != 0) seam12++;
                        invalid += (int)cell.w;
                    }
                    bool advected = invalid == 0 && math.isfinite(maxSpeed) && math.isfinite(maxChange) &&
                        seam01 > 0 && seam12 > 0 && maxSpeed <= after.speed + 1e-6f &&
                        (test != 2 || maxChange > 1e-5f);
                    log.AppendLine($"[Band3D grid advection] {(advected ? "PASS" : "FAILED")} {label}: " +
                        $"L0/L1 blend cells={seam01}, L1/L2 blend cells={seam12}, nonfinite faces={invalid}, " +
                        $"max face speed {after.speed:E3} -> {maxSpeed:E3}, max change={maxChange:E3}");
                    passed &= advected;
                }
            }
            if (passed)
            {
                // The last case is P2G + gravity. Only now replace the input
                // L0 velocity; the earlier cases all read it unchanged.
                int export = solver.FindKernel("ExportProjectedFineVelocity");
                solver.SetBuffer(export, "_Info", _infoBufs[0]);
                solver.SetBuffer(export, "_FineBlockInfos", fineBlockInfos);
                solver.SetBuffer(export, "_FaceFluxR", faceFlux);
                solver.SetBuffer(export, "_ProjectedFineVelocity", p2gVelocity);
                solver.Dispatch(export, Blocks, 1, 1);
                Debug.Log(log.ToString(), this);
            }
            else Debug.LogError(log.ToString(), this);
            return passed;
        }
        finally
        {
            _projectionProbe = false;
            externalBlockLevel = previousLevels;
            externalPhaseTex = previousPhase;
            ReleaseBuffers();
        }
    }

    private void AdvectGrid(ComputeBuffer projected, ComputeBuffer velocityL1, ComputeBuffer velocityL2,
        ComputeBuffer advected, ComputeBuffer stats, float dt)
    {
        int toL1 = solver.FindKernel("RestrictMACToL1");
        solver.SetBuffer(toL1, "_Info", _infoBufs[0]);
        solver.SetBuffer(toL1, "_InfoC", _infoBufs[1]);
        solver.SetBuffer(toL1, "_FaceFluxR", projected);
        solver.SetBuffer(toL1, "_RestrictedVelocity", velocityL1);
        solver.Dispatch(toL1, Blocks, 1, 1);

        int toL2 = solver.FindKernel("RestrictMACToL2");
        solver.SetBuffer(toL2, "_AdvectionL1Info", _infoBufs[1]);
        solver.SetBuffer(toL2, "_InfoC", _infoBufs[2]);
        solver.SetBuffer(toL2, "_AdvectionL1", velocityL1);
        solver.SetBuffer(toL2, "_RestrictedVelocity", velocityL2);
        solver.Dispatch(toL2, Blocks, 1, 1);

        int advect = solver.FindKernel("AdvectGridFlux");
        solver.SetFloat("_AdvectionDt", dt);
        solver.SetBuffer(advect, "_Info", _infoBufs[0]);
        solver.SetBuffer(advect, "_FaceFluxR", projected);
        solver.SetBuffer(advect, "_AdvectionL1Info", _infoBufs[1]);
        solver.SetBuffer(advect, "_AdvectionL2Info", _infoBufs[2]);
        solver.SetBuffer(advect, "_AdvectionL1", velocityL1);
        solver.SetBuffer(advect, "_AdvectionL2", velocityL2);
        solver.SetBuffer(advect, "_AdvectedFlux", advected);
        solver.SetBuffer(advect, "_FluxStats", stats);
        solver.Dispatch(advect, Blocks, 1, 1);
    }

    // ------------------------------------------------------------ CPU builder
    private void BuildSystem()
    {
        _fineRes = gridWidth * baseBlockWidth;
        _top = pyramidLevels - 1;
        if (externalWater != null && externalWater.Length != _fineRes * _fineRes * _fineRes)
        {
            // Unity serialises a null array as an empty one; treat 0 as "not set".
            if (externalWater.Length > 0)
                Debug.LogError($"[GPU3D] externalWater has {externalWater.Length} entries, " +
                               $"expected {_fineRes}^3; using the synthetic surface");
            externalWater = null;
        }
        _blockLevel = BuildLevels();

        _infos = new int2[pyramidLevels][];
        _coefs = new float4[pyramidLevels][];
        _cells = new int[pyramidLevels];

        _infos[0] = BuildBase(out _coefs[0]);
        _cells[0] = _coefs[0].Length;
        _n0 = _cells[0];
        for (int p = 1; p < pyramidLevels; p++)
        {
            _infos[p] = MakeInfo(p);
            _coefs[p] = new float4[CountCells(_infos[p])];
            _cells[p] = _coefs[p].Length;
            if (!GpuBuild)
                RestrictCoefficients(_infos[p - 1], _coefs[p - 1], _infos[p], _coefs[p]);
        }
    }

    private int TotalCells()
    {
        int t = 0;
        for (int p = 0; p < pyramidLevels; p++) t += _cells[p];
        return t;
    }

    private int[] BuildLevels()
    {
        int blockCount = gridWidth * gridWidth * gridWidth;
        if (externalBlockLevel != null && externalBlockLevel.Length > 0)
        {
            if (externalBlockLevel.Length != blockCount)
            {
                Debug.LogError($"[GPU3D] externalBlockLevel has {externalBlockLevel.Length} entries, " +
                               $"expected {blockCount}; using the synthetic layout");
            }
            else
            {
                var copy = (int[])externalBlockLevel.Clone();
                int releasedBlocks = 0, level0Blocks = 0, level1Blocks = 0, coarseBlocks = 0;
                for (int i = 0; i < copy.Length; i++)
                {
                    if (copy[i] < 0) releasedBlocks++;
                    else if (copy[i] == 0) level0Blocks++;
                    else if (copy[i] == 1) level1Blocks++;
                    else coarseBlocks++;
                }
                if (releasedBlocks > 0)
                {
                    Debug.LogError($"[GPU3D] external layout has {releasedBlocks} released blocks (level < 0); " +
                                   "released blocks are not supported yet, clamping them to restLevel");
                    for (int i = 0; i < copy.Length; i++)
                        if (copy[i] < 0) copy[i] = restLevel;
                }
                Debug.Log($"[GPU3D] external layout: L0={level0Blocks} L1={level1Blocks} " +
                          $"coarse={coarseBlocks}, blocks={copy.Length}");
                return copy;
            }
        }

        int res = _fineRes;
        bool[] water = new bool[res * res * res];
        for (int z = 0; z < res; z++)
        for (int y = 0; y < res; y++)
        for (int x = 0; x < res; x++)
            water[I3(x, y, z, res)] = y + 0.5f < SurfaceY(x + 0.5f, z + 0.5f);

        var levels = new int[gridWidth * gridWidth * gridWidth];
        for (int i = 0; i < levels.Length; i++) levels[i] = restLevel;

        void Mark(int x, int y, int z)
        {
            levels[BlockIndex(x / baseBlockWidth, y / baseBlockWidth, z / baseBlockWidth)] = 0;
        }

        for (int z = 0; z < res; z++)
        for (int y = 0; y < res; y++)
        for (int x = 0; x < res; x++)
        {
            bool w = water[I3(x, y, z, res)];
            if (x + 1 < res && water[I3(x + 1, y, z, res)] != w) { Mark(x, y, z); Mark(x + 1, y, z); }
            if (y + 1 < res && water[I3(x, y + 1, z, res)] != w) { Mark(x, y, z); Mark(x, y + 1, z); }
            if (z + 1 < res && water[I3(x, y, z + 1, res)] != w) { Mark(x, y, z); Mark(x, y, z + 1); }
        }

        var ring = (int[])levels.Clone();
        for (int bz = 0; bz < gridWidth; bz++)
        for (int by = 0; by < gridWidth; by++)
        for (int bx = 0; bx < gridWidth; bx++)
        {
            if (levels[BlockIndex(bx, by, bz)] == 0) continue;
            bool near = false;
            for (int dz = -1; dz <= 1 && !near; dz++)
            for (int dy = -1; dy <= 1 && !near; dy++)
            for (int dx = -1; dx <= 1 && !near; dx++)
            {
                int nx = bx + dx, ny = by + dy, nz = bz + dz;
                if (InDomain(nx, ny, nz) && levels[BlockIndex(nx, ny, nz)] == 0) near = true;
            }
            if (near) ring[BlockIndex(bx, by, bz)] = 1;
        }
        return ring;
    }

    private float SurfaceY(float x, float z)
    {
        return surfaceMid
               + amp1 * math.sin(x * 2f * math.PI / math.max(len1, 1e-3f) + phase1)
                       * math.cos(z * 2f * math.PI / math.max(len1 * 0.7f, 1e-3f) + phase1 * 1.3f)
               + amp2 * math.sin(x * 2f * math.PI / math.max(len2, 1e-3f) + phase2)
                       * math.sin(z * 2f * math.PI / math.max(len2 * 1.1f, 1e-3f) + phase2 * 0.7f);
    }

    private int2[] BuildBase(out float4[] coefs)
    {
        int blocks = gridWidth * gridWidth * gridWidth;
        var infos = new int2[blocks];
        int total = 0;
        for (int b = 0; b < blocks; b++)
        {
            int l = _blockLevel[b];
            infos[b] = new int2(l, total);
            total += Width(l) * Width(l) * Width(l);
        }

        coefs = new float4[total];
        _mixedFaces = 0;
        // GPU build: the compute kernels fill _coefBufs from the phase texture.
        if (GpuBuild) return infos;

        bool[] water = new bool[total];
        for (int bz = 0; bz < gridWidth; bz++)
        for (int by = 0; by < gridWidth; by++)
        for (int bx = 0; bx < gridWidth; bx++)
        {
            int b = BlockIndex(bx, by, bz);
            int level = infos[b].x, w = Width(level), off = infos[b].y;
            for (int lz = 0; lz < w; lz++)
            for (int ly = 0; ly < w; ly++)
            for (int lx = 0; lx < w; lx++)
                water[off + I3(lx, ly, lz, w)] = CellWater(bx, by, bz, lx, ly, lz, level);
        }

        for (int bz = 0; bz < gridWidth; bz++)
        for (int by = 0; by < gridWidth; by++)
        for (int bx = 0; bx < gridWidth; bx++)
        {
            int b = BlockIndex(bx, by, bz);
            int level = infos[b].x, w = Width(level), off = infos[b].y;
            for (int lz = 0; lz < w; lz++)
            for (int ly = 0; ly < w; ly++)
            for (int lx = 0; lx < w; lx++)
            {
                int idx = off + I3(lx, ly, lz, w);
                float wx = 0f, wy = 0f, wz = 0f;
                for (int dir = 0; dir < 6; dir++)
                {
                    if (!NeighborCells(infos, bx, by, bz, lx, ly, lz, level, dir,
                            out int c0, out int c1, out int c2, out int c3,
                            out bool sameLevel, out bool finer))
                        continue;

                    float k;
                    if (!finer)
                    {
                        k = (sameLevel ? 1f : 2f / 3f) * FaceMobility(water[idx], water[c0]);
                    }
                    else
                    {
                        k = (2f / 3f) * 0.25f *
                            (FaceMobility(water[idx], water[c0]) +
                             FaceMobility(water[idx], water[c1]) +
                             FaceMobility(water[idx], water[c2]) +
                             FaceMobility(water[idx], water[c3]));
                        if (water[c0] != water[c1] || water[c0] != water[c2] || water[c0] != water[c3])
                            _mixedFaces++;
                    }

                    int axis = dir >> 1;
                    if ((dir & 1) == 0)
                    {
                        if (axis == 0) wx = k; else if (axis == 1) wy = k; else wz = k;
                    }
                }
                coefs[idx] = new float4(0f, -wx, -wy, -wz);
            }
        }

        for (int bz = 0; bz < gridWidth; bz++)
        for (int by = 0; by < gridWidth; by++)
        for (int bx = 0; bx < gridWidth; bx++)
        {
            int b = BlockIndex(bx, by, bz);
            int level = infos[b].x, w = Width(level), off = infos[b].y;
            for (int lz = 0; lz < w; lz++)
            for (int ly = 0; ly < w; ly++)
            for (int lx = 0; lx < w; lx++)
            {
                int idx = off + I3(lx, ly, lz, w);
                float d = 0f;
                for (int dir = 0; dir < 6; dir++)
                {
                    if (!NeighborCells(infos, bx, by, bz, lx, ly, lz, level, dir,
                            out int c0, out _, out _, out _, out _, out bool finer))
                        continue;
                    int axis = dir >> 1;
                    bool negative = (dir & 1) == 0;
                    float own = -FaceComp(coefs[idx], axis);
                    float nbr = -FaceComp(coefs[c0], axis);
                    if (!finer) d += negative ? own : nbr;
                    else if (negative) d += 4f * own;
                    else d += 4f * nbr;
                }
                coefs[idx] = new float4(d, coefs[idx].y, coefs[idx].z, coefs[idx].w);
            }
        }

        return infos;
    }

    private bool CellWater(int bx, int by, int bz, int lx, int ly, int lz, int level)
    {
        if (externalSinglePhase) return true;
        float h = 1 << level;
        float cx = bx * baseBlockWidth + (lx + 0.5f) * h;
        float cy = by * baseBlockWidth + (ly + 0.5f) * h;
        float cz = bz * baseBlockWidth + (lz + 0.5f) * h;
        if (externalWater != null)
        {
            // Two-phase init semantics: the phase texture is defined per fine
            // cell; a block cell takes the phase at its centre. Mixed cells
            // are counted by BuildBase, so the interface must stay inside the
            // level-0 blocks for this to be exact.
            int ix = math.clamp((int)cx, 0, _fineRes - 1);
            int iy = math.clamp((int)cy, 0, _fineRes - 1);
            int iz = math.clamp((int)cz, 0, _fineRes - 1);
            return externalWater[I3(ix, iy, iz, _fineRes)];
        }
        return cy < SurfaceY(cx, cz);
    }

    private float FaceMobility(bool a, bool b)
    {
        if (!phaseMobility) return 1f;
        float ra = a ? 1000f : 1f;
        float rb = b ? 1000f : 1f;
        return 2000f / (ra + rb);
    }

    private static void HaloCoord(int axis, int dir, int c1, int c2, int hw,
        out int hx, out int hy, out int hz)
    {
        bool neg = (dir & 1) == 0;
        if (axis == 0) { hx = neg ? 0 : hw - 1; hy = c1 + 1; hz = c2 + 1; }
        else if (axis == 1) { hx = c1 + 1; hy = neg ? 0 : hw - 1; hz = c2 + 1; }
        else { hx = c1 + 1; hy = c2 + 1; hz = neg ? 0 : hw - 1; }
    }

    private static void NeighborLocal(int axis, int dir, int nw, int c1, int c2,
        out int nx, out int ny, out int nz)
    {
        bool neg = (dir & 1) == 0;
        int f = neg ? nw - 1 : 0;
        if (axis == 0) { nx = f; ny = c1; nz = c2; }
        else if (axis == 1) { nx = c1; ny = f; nz = c2; }
        else { nx = c1; ny = c2; nz = f; }
    }

    private bool NeighborCells(int2[] infos, int bx, int by, int bz, int lx, int ly, int lz,
        int level, int dir, out int c0, out int c1, out int c2, out int c3,
        out bool sameLevel, out bool finer)
    {
        c0 = c1 = c2 = c3 = -1;
        sameLevel = false;
        finer = false;
        int w = Width(level);
        int axis = dir >> 1;
        bool negative = (dir & 1) == 0;
        int dx = axis == 0 ? (negative ? -1 : 1) : 0;
        int dy = axis == 1 ? (negative ? -1 : 1) : 0;
        int dz = axis == 2 ? (negative ? -1 : 1) : 0;
        int nx = lx + dx, ny = ly + dy, nz = lz + dz;
        int bi = BlockIndex(bx, by, bz);
        if (nx >= 0 && nx < w && ny >= 0 && ny < w && nz >= 0 && nz < w)
        {
            c0 = infos[bi].y + I3(nx, ny, nz, w);
            sameLevel = true;
            return true;
        }

        int nbx = bx + dx, nby = by + dy, nbz = bz + dz;
        if (!InDomain(nbx, nby, nbz)) return false;

        int nb = BlockIndex(nbx, nby, nbz);
        int nL = infos[nb].x, nw = Width(nL), nptr = infos[nb].y;
        int p1 = axis == 0 ? ly : lx;
        int p2 = axis == 0 ? lz : axis == 1 ? lz : ly;

        if (nL == level)
        {
            sameLevel = true;
            NeighborLocal(axis, dir, nw, p1, p2, out int ax, out int ay, out int az);
            c0 = nptr + I3(ax, ay, az, nw);
        }
        else if (nL > level)
        {
            NeighborLocal(axis, dir, nw, p1 >> 1, p2 >> 1, out int ax, out int ay, out int az);
            c0 = nptr + I3(ax, ay, az, nw);
        }
        else
        {
            finer = true;
            int t = 0;
            for (int v = 0; v < 2; v++)
            for (int u = 0; u < 2; u++)
            {
                NeighborLocal(axis, dir, nw, (p1 << 1) + u, (p2 << 1) + v,
                    out int ax, out int ay, out int az);
                int ci = nptr + I3(ax, ay, az, nw);
                if (t == 0) c0 = ci; else if (t == 1) c1 = ci;
                else if (t == 2) c2 = ci; else c3 = ci;
                t++;
            }
        }
        return true;
    }

    private int2[] MakeInfo(int p)
    {
        int blocks = gridWidth * gridWidth * gridWidth;
        var infos = new int2[blocks];
        int total = 0;
        for (int b = 0; b < blocks; b++)
        {
            int l = math.max(p, _blockLevel[b]);
            infos[b] = new int2(l, total);
            total += Width(l) * Width(l) * Width(l);
        }
        return infos;
    }

    private int CountCells(int2[] infos)
    {
        int total = 0;
        for (int b = 0; b < infos.Length; b++)
        {
            if (infos[b].x < 0) continue;
            int w = Width(infos[b].x);
            total += w * w * w;
        }
        return total;
    }

    private void RestrictCoefficients(int2[] infoF, float4[] coefF, int2[] infoC, float4[] coefC)
    {
        for (int bz = 0; bz < gridWidth; bz++)
        for (int by = 0; by < gridWidth; by++)
        for (int bx = 0; bx < gridWidth; bx++)
        {
            int b = BlockIndex(bx, by, bz);
            int levelF = infoF[b].x;
            if (levelF < 0) continue;
            int levelC = infoC[b].x;
            int phc = infoC[b].y;
            int wF = Width(levelF), hw = wF + 2;
            float4[] halo = new float4[hw * hw * hw];
            FillHaloCoef(infoF, coefF, bx, by, bz, halo);

            if (levelF < levelC)
            {
                int wC = Width(levelC);
                for (int cz = 0; cz < wC; cz++)
                for (int cy = 0; cy < wC; cy++)
                for (int cx = 0; cx < wC; cx++)
                {
                    float4 acc = float4.zero;
                    for (int zz = 0; zz < 2; zz++)
                    for (int yy = 0; yy < 2; yy++)
                    for (int xx = 0; xx < 2; xx++)
                    {
                        float4 f = halo[I3(cx * 2 + xx + 1, cy * 2 + yy + 1, cz * 2 + zz + 1, hw)];
                        acc.x += f.x;
                        if (xx == 0) acc.y += f.y; else acc.x += f.y * 2f;
                        if (yy == 0) acc.z += f.z; else acc.x += f.z * 2f;
                        if (zz == 0) acc.w += f.w; else acc.x += f.w * 2f;
                    }
                    coefC[phc + I3(cx, cy, cz, wC)] = acc;
                }
            }
            else
            {
                for (int z = 0; z < wF; z++)
                for (int y = 0; y < wF; y++)
                for (int x = 0; x < wF; x++)
                {
                    float4 f = halo[I3(x + 1, y + 1, z + 1, hw)];
                    if (f.x == 0f) continue;
                    // 3D: a coarse face spans 2x2 = 4 fine cells (2D doubles)
                    if (x == 0 && bx > 0 && infoF[BlockIndex(bx - 1, by, bz)].x < infoC[BlockIndex(bx - 1, by, bz)].x) f.y *= 4f;
                    if (y == 0 && by > 0 && infoF[BlockIndex(bx, by - 1, bz)].x < infoC[BlockIndex(bx, by - 1, bz)].x) f.z *= 4f;
                    if (z == 0 && bz > 0 && infoF[BlockIndex(bx, by, bz - 1)].x < infoC[BlockIndex(bx, by, bz - 1)].x) f.w *= 4f;
                    coefC[phc + I3(x, y, z, wF)] = f;
                }
            }
        }
    }

    private void FillHaloCoef(int2[] infos, float4[] coefs, int bx, int by, int bz, float4[] halo)
    {
        int b = BlockIndex(bx, by, bz);
        int level = infos[b].x;
        int w = Width(level), hw = w + 2, off = infos[b].y;
        for (int z = 0; z < w; z++)
        for (int y = 0; y < w; y++)
        for (int x = 0; x < w; x++)
            halo[I3(x + 1, y + 1, z + 1, hw)] = coefs[off + I3(x, y, z, w)];

        for (int dir = 0; dir < 6; dir++)
        {
            int axis = dir >> 1;
            bool negative = (dir & 1) == 0;
            int dx = axis == 0 ? (negative ? -1 : 1) : 0;
            int dy = axis == 1 ? (negative ? -1 : 1) : 0;
            int dz = axis == 2 ? (negative ? -1 : 1) : 0;
            int nbx = bx + dx, nby = by + dy, nbz = bz + dz;
            if (!InDomain(nbx, nby, nbz)) continue;
            int nb = BlockIndex(nbx, nby, nbz);
            int nL = infos[nb].x;
            if (nL < 0) continue;
            int nw = Width(nL), nptr = infos[nb].y;

            for (int c1 = 0; c1 < w; c1++)
            for (int c2 = 0; c2 < w; c2++)
            {
                HaloCoord(axis, dir, c1, c2, hw, out int hx, out int hy, out int hz);
                if (nL == level)
                {
                    NeighborLocal(axis, dir, nw, c1, c2, out int nx, out int ny, out int nz);
                    halo[I3(hx, hy, hz, hw)] = coefs[nptr + I3(nx, ny, nz, nw)];
                }
                else if (nL > level)
                {
                    NeighborLocal(axis, dir, nw, c1 >> 1, c2 >> 1, out int nx, out int ny, out int nz);
                    halo[I3(hx, hy, hz, hw)] = coefs[nptr + I3(nx, ny, nz, nw)];
                }
                else
                {
                    NeighborLocal(axis, dir, nw, c1 << 1, c2 << 1, out int nx, out int ny, out int nz);
                    halo[I3(hx, hy, hz, hw)] = coefs[nptr + I3(nx, ny, nz, nw)];
                }
            }
        }
    }

    private void FillHaloVelocity(float3[] v, int2[] infos, int bx, int by, int bz, float3[] halo)
    {
        int b = BlockIndex(bx, by, bz);
        int level = infos[b].x;
        int w = Width(level), hw = w + 2, off = infos[b].y;
        for (int z = 0; z < w; z++)
        for (int y = 0; y < w; y++)
        for (int x = 0; x < w; x++)
            halo[I3(x + 1, y + 1, z + 1, hw)] = v[off + I3(x, y, z, w)];

        for (int dir = 0; dir < 6; dir++)
        {
            int axis = dir >> 1;
            bool negative = (dir & 1) == 0;
            int dx = axis == 0 ? (negative ? -1 : 1) : 0;
            int dy = axis == 1 ? (negative ? -1 : 1) : 0;
            int dz = axis == 2 ? (negative ? -1 : 1) : 0;
            int nbx = bx + dx, nby = by + dy, nbz = bz + dz;
            if (!InDomain(nbx, nby, nbz)) continue;
            int nb = BlockIndex(nbx, nby, nbz);
            int nL = infos[nb].x;
            if (nL < 0) continue;
            int nw = Width(nL), nptr = infos[nb].y;

            for (int c1 = 0; c1 < w; c1++)
            for (int c2 = 0; c2 < w; c2++)
            {
                HaloCoord(axis, dir, c1, c2, hw, out int hx, out int hy, out int hz);
                if (nL == level)
                {
                    NeighborLocal(axis, dir, nw, c1, c2, out int nx, out int ny, out int nz);
                    halo[I3(hx, hy, hz, hw)] = v[nptr + I3(nx, ny, nz, nw)];
                }
                else if (nL > level)
                {
                    NeighborLocal(axis, dir, nw, c1 >> 1, c2 >> 1, out int nx, out int ny, out int nz);
                    halo[I3(hx, hy, hz, hw)] = v[nptr + I3(nx, ny, nz, nw)];
                }
                else
                {
                    float3 s = float3.zero;
                    for (int vv = 0; vv < 2; vv++)
                    for (int uu = 0; uu < 2; uu++)
                    {
                        NeighborLocal(axis, dir, nw, (c1 << 1) + uu, (c2 << 1) + vv,
                            out int nx, out int ny, out int nz);
                        s += v[nptr + I3(nx, ny, nz, nw)];
                    }
                    halo[I3(hx, hy, hz, hw)] = s * 0.25f;
                }
            }
        }
    }

    // ------------------------------------------------------------------- RHS
    private float[] _rhsHost;

    // Trilinear sample of an externally provided cell-centred velocity field
    // (fine-grid resolution). Coordinates are in fine cells.
    private static float3 SampleVelocityGrid(float3[] grid, int res, float x, float y, float z)
    {
        float fx = math.clamp(x, 0f, res - 1.001f);
        float fy = math.clamp(y, 0f, res - 1.001f);
        float fz = math.clamp(z, 0f, res - 1.001f);
        int ix = (int)math.floor(fx), iy = (int)math.floor(fy), iz = (int)math.floor(fz);
        int jx = math.min(ix + 1, res - 1);
        int jy = math.min(iy + 1, res - 1);
        int jz = math.min(iz + 1, res - 1);
        float tx = fx - ix, ty = fy - iy, tz = fz - iz;
        float3 c000 = grid[I3(ix, iy, iz, res)];
        float3 c100 = grid[I3(jx, iy, iz, res)];
        float3 c010 = grid[I3(ix, jy, iz, res)];
        float3 c110 = grid[I3(jx, jy, iz, res)];
        float3 c001 = grid[I3(ix, iy, jz, res)];
        float3 c101 = grid[I3(jx, iy, jz, res)];
        float3 c011 = grid[I3(ix, jy, jz, res)];
        float3 c111 = grid[I3(jx, jy, jz, res)];
        float3 c00 = math.lerp(c000, c100, tx);
        float3 c01 = math.lerp(c010, c110, tx);
        float3 c10 = math.lerp(c001, c101, tx);
        float3 c11 = math.lerp(c011, c111, tx);
        return math.lerp(math.lerp(c00, c01, ty), math.lerp(c10, c11, ty), tz);
    }

    private void BuildRightHandSide()
    {
        int n = _n0;
        _rhsHost = new float[n];
        // GPU build: the RHS kernel writes _bBufs[0] (and the host array is
        // only used to size/zero the buffer).
        if (GpuBuild) return;
        int2[] infos = _infos[0];
        float4[] coefs = _coefs[0];

        // External divergence (from the GPU P2G/projection): b_cell = div(centre) * h^3,
        // which is the volume sum of h^3 fine divergence values.
        bool useDiv = externalDivergence != null &&
                      externalDivergence.Length == _fineRes * _fineRes * _fineRes;
        if (externalDivergence != null && externalDivergence.Length > 0 && !useDiv)
            Debug.LogError($"[GPU3D] externalDivergence has {externalDivergence.Length} entries, " +
                           $"expected {_fineRes}^3; falling back to the velocity field");

        float3[] vel = null;
        System.Func<float, float, float, float3> sample = null;
        if (!useDiv)
        {
            if (externalVelocity != null && externalVelocity.Length == _fineRes * _fineRes * _fineRes)
            {
                var ext = externalVelocity;
                int res = _fineRes;
                sample = (x, y, z) => SampleVelocityGrid(ext, res, x, y, z);
            }
            else
            {
                if (externalVelocity != null && externalVelocity.Length > 0)
                    Debug.LogError($"[GPU3D] externalVelocity has {externalVelocity.Length} entries, " +
                                   $"expected {_fineRes}^3; using the synthetic noise field");
                int spacing = math.max(1, velocityNoiseCells);
                int lat = _fineRes / spacing + 2;
                var rng = new Random((uint)rhsSeed);
                var lattice = new float3[lat * lat * lat];
                for (int z = 0; z < lat; z++)
                for (int y = 0; y < lat; y++)
                for (int x = 0; x < lat; x++)
                    lattice[I3(x, y, z, lat)] = new float3(
                        rng.NextFloat(-1f, 1f), rng.NextFloat(-1f, 1f), rng.NextFloat(-1f, 1f));

                float3 VelAt(float x, float y, float z)
                {
                    float fx = x / spacing, fy = y / spacing, fz = z / spacing;
                    int ix = (int)math.floor(fx), iy = (int)math.floor(fy), iz = (int)math.floor(fz);
                    float tx = fx - ix, ty = fy - iy, tz = fz - iz;
                    ix = math.clamp(ix, 0, lat - 2);
                    iy = math.clamp(iy, 0, lat - 2);
                    iz = math.clamp(iz, 0, lat - 2);
                    float3 c000 = lattice[I3(ix, iy, iz, lat)];
                    float3 c100 = lattice[I3(ix + 1, iy, iz, lat)];
                    float3 c010 = lattice[I3(ix, iy + 1, iz, lat)];
                    float3 c110 = lattice[I3(ix + 1, iy + 1, iz, lat)];
                    float3 c001 = lattice[I3(ix, iy, iz + 1, lat)];
                    float3 c101 = lattice[I3(ix + 1, iy, iz + 1, lat)];
                    float3 c011 = lattice[I3(ix, iy + 1, iz + 1, lat)];
                    float3 c111 = lattice[I3(ix + 1, iy + 1, iz + 1, lat)];
                    float3 c00 = math.lerp(c000, c100, tx);
                    float3 c01 = math.lerp(c010, c110, tx);
                    float3 c10 = math.lerp(c001, c101, tx);
                    float3 c11 = math.lerp(c011, c111, tx);
                    return math.lerp(math.lerp(c00, c01, ty), math.lerp(c10, c11, ty), tz);
                }
                sample = VelAt;
            }

            vel = new float3[n];
            for (int bz = 0; bz < gridWidth; bz++)
            for (int by = 0; by < gridWidth; by++)
            for (int bx = 0; bx < gridWidth; bx++)
            {
                int bi = BlockIndex(bx, by, bz);
                int level = infos[bi].x, w = Width(level), off = infos[bi].y;
                float h = 1 << level;
                for (int lz = 0; lz < w; lz++)
                for (int ly = 0; ly < w; ly++)
                for (int lx = 0; lx < w; lx++)
                {
                    float cx = bx * baseBlockWidth + (lx + 0.5f) * h;
                    float cy = by * baseBlockWidth + (ly + 0.5f) * h;
                    float cz = bz * baseBlockWidth + (lz + 0.5f) * h;
                    vel[off + I3(lx, ly, lz, w)] = sample(cx, cy, cz);
                }
            }
        }

        float sum = 0f;
        for (int bz = 0; bz < gridWidth; bz++)
        for (int by = 0; by < gridWidth; by++)
        for (int bx = 0; bx < gridWidth; bx++)
        {
            int bi = BlockIndex(bx, by, bz);
            int level = infos[bi].x, w = Width(level), off = infos[bi].y;
            float h = 1 << level;

            if (useDiv)
            {
                for (int lz = 0; lz < w; lz++)
                for (int ly = 0; ly < w; ly++)
                for (int lx = 0; lx < w; lx++)
                {
                    int ix = math.clamp(bx * baseBlockWidth + lx * (int)h, 0, _fineRes - 1);
                    int iy = math.clamp(by * baseBlockWidth + ly * (int)h, 0, _fineRes - 1);
                    int iz = math.clamp(bz * baseBlockWidth + lz * (int)h, 0, _fineRes - 1);
                    float val = externalDivergence[I3(ix, iy, iz, _fineRes)] * h * h * h;
                    _rhsHost[off + I3(lx, ly, lz, w)] = val;
                    sum += val;
                }
                continue;
            }

            int hw = w + 2, hwh = hw * hw;
            var hv = new float3[hw * hw * hw];
            FillHaloVelocity(vel, infos, bx, by, bz, hv);
            for (int lz = 0; lz < w; lz++)
            for (int ly = 0; ly < w; ly++)
            for (int lx = 0; lx < w; lx++)
            {
                int idx = I3(lx + 1, ly + 1, lz + 1, hw);
                float3 uv = hv[idx];
                float3 up = hv[idx + 1];
                float3 vp = hv[idx + hw];
                float3 wp = hv[idx + hwh];
                float val = (up.x - uv.x + vp.y - uv.y + wp.z - uv.z) * h * h;
                _rhsHost[off + I3(lx, ly, lz, w)] = val;
                sum += val;
            }
        }

        float mean = sum / n;
        for (int i = 0; i < n; i++) _rhsHost[i] -= mean;
    }

    // ---------------------------------------------------------------- buffers
    private void AllocateBuffers()
    {
        int blocks = gridWidth * gridWidth * gridWidth;
        _infoBufs = new ComputeBuffer[pyramidLevels];
        _coefBufs = new ComputeBuffer[pyramidLevels];
        _xBufs = new ComputeBuffer[pyramidLevels];
        _bBufs = new ComputeBuffer[pyramidLevels];

        for (int p = 0; p < pyramidLevels; p++)
        {
            int cells = _cells[p];
            _infoBufs[p] = new ComputeBuffer(blocks, 8);
            _infoBufs[p].SetData(_infos[p]);
            _coefBufs[p] = new ComputeBuffer(cells, 16);
            // GPU build overwrites every cell, so the zero host array need
            // not be uploaded (it only sizes the buffer).
            if (!GpuBuild) _coefBufs[p].SetData(_coefs[p]);
            _xBufs[p] = new ComputeBuffer(cells, 4);
            _xBufs[p].SetData(new float[cells]);
            _bBufs[p] = new ComputeBuffer(cells, 4);
            var zero = new float[cells];
            if (p == 0) Array.Copy(_rhsHost, zero, cells);
            _bBufs[p].SetData(zero);
        }

        _rhs = new ComputeBuffer(_n0, 4);
        _rhs.SetData(_rhsHost);
        _sol = NewFloat(_n0);
        _solTmp = NewFloat(_n0);
        _r = NewFloat(_n0);
        _p = NewFloat(_n0);
        _pTmp = NewFloat(_n0);
        _ap = NewFloat(_n0);

        _dotGroups = (_n0 + 255) / 256;
        _partials = new ComputeBuffer(_dotGroups, 4);
        _ones = NewFloat(_n0);
        var ones = new float[_n0];
        for (int i = 0; i < ones.Length; i++) ones[i] = 1f;
        _ones.SetData(ones);
        if (packedSolver != null) _coefMismatch = new ComputeBuffer(1, 4);
        _partialHost = new float[_dotGroups];

        BuildPackedLevels();
    }

    // Packed block-level smoothers: level 0 = 16^3 blocks (512 words/block),
    // level 1 = 8^3 blocks (64 words/block). Each level has its own kernels,
    // slot tables and buffers; nothing branches per level inside a kernel.
    private void BuildPackedLevels()
    {
        _packed = new PackedLevel[2];
        for (int p = 0; p < 2 && p < pyramidLevels; p++) BuildPackedLevel(p);
    }

    private void BuildPackedLevel(int p)
    {
        var pl = new PackedLevel { level = p };
        int blocks = gridWidth * gridWidth * gridWidth;
        pl.slotOfBlock = new int[blocks];
        for (int i = 0; i < blocks; i++) pl.slotOfBlock[i] = -1;

        var blockList = new List<int>();
        for (int b = 0; b < blocks; b++)
        {
            if (_infos[p][b].x != p) continue;
            pl.slotOfBlock[b] = blockList.Count;
            blockList.Add(b);
        }
        pl.slots = blockList.Count;
        if (pl.slots == 0) return;

        pl.blockOfSlot = blockList.ToArray();
        pl.cellBaseOfSlot = new int[pl.slots];
        for (int s = 0; s < pl.slots; s++)
            pl.cellBaseOfSlot[s] = _infos[p][pl.blockOfSlot[s]].y;
        int w = Width(p);
        pl.wordsPerBlock = w * w * w / 8; // 16^3 -> 512, 8^3 -> 64
        pl.chunks = pl.wordsPerBlock / 64;
        pl.W = pl.slots * pl.wordsPerBlock;

        pl.slotOfBlockBuf = new ComputeBuffer(blocks, 4);
        pl.slotOfBlockBuf.SetData(pl.slotOfBlock);
        pl.blockOfSlotBuf = new ComputeBuffer(pl.slots, 4);
        pl.blockOfSlotBuf.SetData(pl.blockOfSlot);
        pl.cellBaseOfSlotBuf = new ComputeBuffer(pl.slots, 4);
        pl.cellBaseOfSlotBuf.SetData(pl.cellBaseOfSlot);

        pl.redP = new ComputeBuffer(pl.W, 16);
        pl.blackP = new ComputeBuffer(pl.W, 16);
        pl.B = new ComputeBuffer(2 * pl.W, 16);
        // Level 0 stores one 6-face code word per 4 cells (2 colours' worth);
        // level 1 keeps the three float4 coefficient planes per colour.
        pl.C = new ComputeBuffer((pl.level == 0 ? 2 : 6) * pl.W, 16);
        pl.ready = true;
        _packed[p] = pl;
    }

    private static ComputeBuffer NewFloat(int n) => new ComputeBuffer(n, 4);

    private void FindKernels()
    {
        _kSmooth = solver.FindKernel("Smooth");
        _kRestrict = solver.FindKernel("Restrict");
        _kProlongate = solver.FindKernel("Prolongate");
        _kCoarse = solver.FindKernel("CoarseSolve");
        _kMatVec = solver.FindKernel("MatVec");
        _kResidual = solver.FindKernel("Residual");
        _kDot = solver.FindKernel("DotPartial");
        _kCopy = solver.FindKernel("CopyVec");
        _kZero = solver.FindKernel("ZeroVec");
        _kAxpy = solver.FindKernel("Axpy");
        _kBuildBaseCoef = solver.FindKernel("BuildBaseCoef");
        _kRestrictCoef = solver.FindKernel("RestrictCoef");
        _kBuildRhs = solver.FindKernel("BuildRhs");

        if (packedSolver != null && _packed != null && _packed[0] != null)
        {
            _packed[0].kClear = packedSolver.FindKernel("PackedClear");
            _packed[0].kPackP = packedSolver.FindKernel("PackedPackPressure");
            _packed[0].kPackB = packedSolver.FindKernel("PackedPackRhs");
            _packed[0].kPackC = packedSolver.FindKernel("PackedPackCoef");
            _packed[0].kUnpack = packedSolver.FindKernel("PackedUnpack");
            _packed[0].kRed = packedSolver.FindKernel("PackedRelaxRed");
            _packed[0].kBlack = packedSolver.FindKernel("PackedRelaxBlack");
        }
        if (packedSolver != null && _packed != null && _packed[1] != null)
        {
            _packed[1].kClear = packedSolver.FindKernel("PackedL1Clear");
            _packed[1].kPackP = packedSolver.FindKernel("PackedL1PackPressure");
            _packed[1].kPackB = packedSolver.FindKernel("PackedL1PackRhs");
            _packed[1].kPackC = packedSolver.FindKernel("PackedL1PackCoef");
            _packed[1].kUnpack = packedSolver.FindKernel("PackedL1Unpack");
            _packed[1].kRed = packedSolver.FindKernel("PackedL1RelaxRed");
            _packed[1].kBlack = packedSolver.FindKernel("PackedL1RelaxBlack");
        }
    }

    public void ReleaseBuffers()
    {
        _fixedGrid?.Dispose();
        _fixedGrid = null;
        void R(ComputeBuffer b) { if (b != null) b.Release(); }
        if (_infoBufs != null) foreach (var b in _infoBufs) R(b);
        if (_coefBufs != null) foreach (var b in _coefBufs) R(b);
        if (_xBufs != null) foreach (var b in _xBufs) R(b);
        if (_bBufs != null) foreach (var b in _bBufs) R(b);
        R(_rhs); R(_sol); R(_solTmp); R(_r); R(_p); R(_pTmp); R(_ap); R(_partials);
        R(_ones); _ones = null;
        R(_coefMismatch); _coefMismatch = null;
        if (_packed != null)
        {
            foreach (var pl in _packed)
            {
                if (pl == null) continue;
                R(pl.slotOfBlockBuf); R(pl.blockOfSlotBuf); R(pl.cellBaseOfSlotBuf);
                R(pl.redP); R(pl.blackP); R(pl.B); R(pl.C);
                pl.ready = false;
            }
            _packed = null;
        }
        _infoBufs = null; _coefBufs = null; _xBufs = null; _bBufs = null;
        _rhs = _sol = _solTmp = _r = _p = _pTmp = _ap = _partials = null;
    }

    private void OnDisable() => ReleaseBuffers();

    // ------------------------------------------------------------- dispatches
    private int Blocks => gridWidth * gridWidth * gridWidth;
    private int Sweeps(int p) => p == 0 ? sweepsLevel0 : sweepsCoarse;

    private void BindLevel(int k, int p)
    {
        solver.SetBuffer(k, "_Info", _infoBufs[p]);
        solver.SetBuffer(k, "_Coef", _coefBufs[p]);
        solver.SetBuffer(k, "_X", _xBufs[p]);
        solver.SetBuffer(k, "_B", _bBufs[p]);
    }

    private void DispatchSmooth(int p, int phase)
    {
        solver.SetInt("_Level", p);
        solver.SetInt("_Phase", phase);
        BindLevel(_kSmooth, p);
        solver.Dispatch(_kSmooth, Blocks, 1, 1);
    }

    private void DispatchRestrict(int p)
    {
        BindLevel(_kRestrict, p);
        solver.SetBuffer(_kRestrict, "_InfoC", _infoBufs[p + 1]);
        solver.SetBuffer(_kRestrict, "_XC", _xBufs[p + 1]);
        solver.SetBuffer(_kRestrict, "_BC", _bBufs[p + 1]);
        solver.Dispatch(_kRestrict, Blocks, 1, 1);
    }

    private void DispatchProlongate(int p)
    {
        BindLevel(_kProlongate, p);
        solver.SetBuffer(_kProlongate, "_InfoC", _infoBufs[p + 1]);
        solver.SetBuffer(_kProlongate, "_XC", _xBufs[p + 1]);
        solver.Dispatch(_kProlongate, Blocks, 1, 1);
    }

    private void DispatchCoarse()
    {
        BindLevel(_kCoarse, _top);
        solver.Dispatch(_kCoarse, 1, 1, 1);
    }

    private void VCycleRec(int p, int mu)
    {
        if (p >= _top) { DispatchCoarse(); return; }
        PreSmoothLevel(p);
        DispatchRestrict(p);
        for (int k = 0; k < mu; k++) VCycleRec(p + 1, mu);
        DispatchProlongate(p);
        PostSmoothLevel(p);
    }

    private void FCycleRec(int p)
    {
        if (p >= _top) { DispatchCoarse(); return; }
        PreSmoothLevel(p);
        DispatchRestrict(p);
        VCycleRec(p + 1, 1);
        FCycleRec(p + 1);
        DispatchProlongate(p);
        PostSmoothLevel(p);
    }

    // Levels 0 and 1 each use their own packed red/black smoother (16^3 and
    // 8^3 word layouts, separate kernels); the block level 2 and the uniform
    // levels 3+ keep the old per-cell sweeps.
    private bool PackedEnabled(int p) =>
        packedSolver != null && (p == 0 ? usePackedLevel0 && baseBlockWidth == 16
            : p == 1 && usePackedLevel1 && !_projectionProbe);

    private void PreSmoothLevel(int p)
    {
        if (p < 2 && PackedEnabled(p) && _packed != null && _packed[p] != null && _packed[p].ready)
        {
            PackedPreSmooth(_packed[p]);
            return;
        }
        for (int it = 0; it < Sweeps(p); it++) { DispatchSmooth(p, 0); DispatchSmooth(p, 1); }
    }

    private void PostSmoothLevel(int p)
    {
        if (p < 2 && PackedEnabled(p) && _packed != null && _packed[p] != null && _packed[p].ready)
        {
            PackedPostSmooth(_packed[p]);
            return;
        }
        for (int it = 0; it < Sweeps(p); it++) { DispatchSmooth(p, 1); DispatchSmooth(p, 0); }
    }

    // -------------------------------------------------- packed block levels
    private void BindPackedBase(PackedLevel pl, int k)
    {
        packedSolver.SetBuffer(k, "_SlotOfBlock", pl.slotOfBlockBuf);
        packedSolver.SetBuffer(k, "_BlockOfSlot", pl.blockOfSlotBuf);
        packedSolver.SetBuffer(k, "_CellBaseOfSlot", pl.cellBaseOfSlotBuf);
        packedSolver.SetBuffer(k, "_PackedB", pl.B);
        packedSolver.SetBuffer(k, "_PackedC", pl.C);
        packedSolver.SetBuffer(k, "_Info", _infoBufs[pl.level]);
        packedSolver.SetBuffer(k, "_Coef", _coefBufs[pl.level]);
        packedSolver.SetBuffer(k, "_X", _xBufs[pl.level]);
        packedSolver.SetBuffer(k, "_B", _bBufs[pl.level]);
        packedSolver.SetInt("_PackedW", pl.W);
        packedSolver.SetInt("_PackedSlots", pl.slots);
        packedSolver.SetFloat("_PackedOmega", omega);
    }

    private void PackPackedCoefficients(PackedLevel pl)
    {
        if (pl.level == 0 && _coefMismatch != null) _coefMismatch.SetData(_mismatchZero);
        for (int color = 0; color < 2; color++)
        {
            int k = pl.kPackC;
            BindPackedBase(pl, k);
            if (pl.level == 0 && _coefMismatch != null)
                packedSolver.SetBuffer(k, "_CoefMismatch", _coefMismatch);
            packedSolver.SetInt("_PackedColor", color);
            packedSolver.Dispatch(k, pl.slots * pl.chunks, 1, 1);
        }
        if (pl.level == 0 && _coefMismatch != null)
        {
            _coefMismatch.GetData(_mismatchHost);
            if (_mismatchHost[0] > 0)
                Debug.LogError($"[GPU3D] L0 coefficient codes: {_mismatchHost[0]} values outside the " +
                               "table (mixed cross-level faces?). The layout should keep mixed=0.");
        }
    }

    private static readonly uint[] _mismatchZero = { 0u };
    private readonly uint[] _mismatchHost = new uint[1];

    // Pack this level's current iterate into its red/black pressure words.
    private void PackedPackPressure(PackedLevel pl, int g)
    {
        for (int color = 0; color < 2; color++)
        {
            int k = pl.kPackP;
            BindPackedBase(pl, k);
            packedSolver.SetInt("_PackedColor", color);
            packedSolver.SetBuffer(k, "_PackedRedP", pl.redP);
            packedSolver.SetBuffer(k, "_PackedBlackP", pl.blackP);
            packedSolver.Dispatch(k, g, 1, 1);
        }
    }

    private void PackedPreSmooth(PackedLevel pl)
    {
        int g = pl.slots * pl.chunks;
        PackedPackPressure(pl, g);

        for (int color = 0; color < 2; color++)
        {
            int k = pl.kPackB;
            BindPackedBase(pl, k);
            packedSolver.SetInt("_PackedColor", color);
            packedSolver.Dispatch(k, g, 1, 1);
        }

        for (int it = 0; it < Sweeps(pl.level); it++)
        {
            DispatchPackedRelax(pl, 0);
            DispatchPackedRelax(pl, 1);
        }

        for (int color = 0; color < 2; color++) DispatchPackedUnpack(pl, color);
    }

    private void PackedPostSmooth(PackedLevel pl)
    {
        int g = pl.slots * pl.chunks;
        PackedPackPressure(pl, g);

        for (int it = 0; it < Sweeps(pl.level); it++)
        {
            DispatchPackedRelax(pl, 1);
            DispatchPackedRelax(pl, 0);
        }

        for (int color = 0; color < 2; color++) DispatchPackedUnpack(pl, color);
    }

    private void DispatchPackedRelax(PackedLevel pl, int color)
    {
        int k = color == 0 ? pl.kRed : pl.kBlack;
        BindPackedBase(pl, k);
        packedSolver.SetInt("_PackedColor", color);
        packedSolver.SetFloat("_PackedOmega", omega);
        packedSolver.SetBuffer(k, "_PackedOwnP", color == 0 ? pl.redP : pl.blackP);
        packedSolver.SetBuffer(k, "_PackedOppP", color == 0 ? pl.blackP : pl.redP);
        packedSolver.Dispatch(k, pl.slots * pl.chunks, 1, 1);
    }

    private void DispatchPackedUnpack(PackedLevel pl, int color)
    {
        int k = pl.kUnpack;
        BindPackedBase(pl, k);
        packedSolver.SetInt("_PackedColor", color);
        packedSolver.SetBuffer(k, "_PackedRedP", pl.redP);
        packedSolver.SetBuffer(k, "_PackedBlackP", pl.blackP);
        packedSolver.Dispatch(k, pl.slots * pl.chunks, 1, 1);
    }

    private void RunCycle()
    {
        if (_projectionProbe) VCycleRec(0, 1);
        else if (fCycle) FCycleRec(0);
        else VCycleRec(0, Mathf.Max(1, cycleMu));
    }

    private void ZeroAllLevels()
    {
        for (int p = 0; p < pyramidLevels; p++)
            DispatchZero(_xBufs[p], _cells[p]);
    }

    private void DispatchZero(ComputeBuffer dst, int n)
    {
        solver.SetInt("_N", n);
        solver.SetBuffer(_kZero, "_Out", dst);
        solver.Dispatch(_kZero, (n + 255) / 256, 1, 1);
    }

    private void DispatchCopy(ComputeBuffer src, ComputeBuffer dst)
    {
        solver.SetInt("_N", _n0);
        solver.SetBuffer(_kCopy, "_A", src);
        solver.SetBuffer(_kCopy, "_Out", dst);
        solver.Dispatch(_kCopy, (_n0 + 255) / 256, 1, 1);
    }

    private void DispatchAxpy(ComputeBuffer a, ComputeBuffer v, ComputeBuffer dst, float alpha)
    {
        solver.SetInt("_N", _n0);
        solver.SetFloat("_Alpha", alpha);
        solver.SetBuffer(_kAxpy, "_A", a);
        solver.SetBuffer(_kAxpy, "_V", v);
        solver.SetBuffer(_kAxpy, "_Out", dst);
        solver.Dispatch(_kAxpy, (_n0 + 255) / 256, 1, 1);
    }

    private void DispatchMatVec(ComputeBuffer x, ComputeBuffer dst)
    {
        BindLevel(_kMatVec, 0);
        solver.SetBuffer(_kMatVec, "_X", x);
        solver.SetBuffer(_kMatVec, "_Out", dst);
        solver.Dispatch(_kMatVec, Blocks, 1, 1);
    }

    private void DispatchResidual(ComputeBuffer sol, ComputeBuffer rhs, ComputeBuffer dst)
    {
        BindLevel(_kResidual, 0);
        solver.SetBuffer(_kResidual, "_X", sol);
        solver.SetBuffer(_kResidual, "_B", rhs);
        solver.SetBuffer(_kResidual, "_Out", dst);
        solver.Dispatch(_kResidual, Blocks, 1, 1);
    }

    // blocking readback of the residual data
    private float Dot(ComputeBuffer a, ComputeBuffer b)
    {
        solver.SetInt("_N", _n0);
        solver.SetBuffer(_kDot, "_A", a);
        solver.SetBuffer(_kDot, "_V", b);
        solver.SetBuffer(_kDot, "_Partials", _partials);
        solver.Dispatch(_kDot, _dotGroups, 1, 1);
        _partials.GetData(_partialHost);
        double s = 0;
        for (int i = 0; i < _partialHost.Length; i++) s += _partialHost[i];
        return (float)s;
    }

    private void RunGpuCoefficients()
    {
        solver.SetInt("_PhaseMobility", _projectionProbe || phaseMobility ? 1 : 0);
        solver.SetInt("_UsePhysicalFaceGeometry", _projectionProbe ? 1 : 0);

        solver.SetBuffer(_kBuildBaseCoef, "_Info", _infoBufs[0]);
        solver.SetTexture(_kBuildBaseCoef, "_PhaseR", externalPhaseTex);
        solver.SetBuffer(_kBuildBaseCoef, "_CoefW", _coefBufs[0]);
        solver.Dispatch(_kBuildBaseCoef, Blocks, 1, 1);

        for (int p = 0; p + 1 < pyramidLevels; p++)
        {
            solver.SetBuffer(_kRestrictCoef, "_Info", _infoBufs[p]);
            solver.SetBuffer(_kRestrictCoef, "_InfoC", _infoBufs[p + 1]);
            solver.SetBuffer(_kRestrictCoef, "_Coef", _coefBufs[p]);
            solver.SetBuffer(_kRestrictCoef, "_CoefW", _coefBufs[p + 1]);
            solver.Dispatch(_kRestrictCoef, Blocks, 1, 1);
        }

    }

    private void RunGpuTextureRhs()
    {
        solver.SetBuffer(_kBuildRhs, "_Info", _infoBufs[0]);
        solver.SetBuffer(_kBuildRhs, "_B", _bBufs[0]);
        solver.SetTexture(_kBuildRhs, "_DivR", externalDivergenceTex);
        solver.Dispatch(_kBuildRhs, Blocks, 1, 1);
        CopyMeanFreeRhs();
    }

    private void CopyMeanFreeRhs()
    {
        float sum = Dot(_bBufs[0], _ones);
        DispatchAxpy(_bBufs[0], _ones, _rhs, -sum / _n0);
    }

    // r -= mean(r). A*1 = 0 for the all-Neumann operator, so the constant is
    // pure nullspace; leaving float drift in it corrupts rz/beta late in CG.
    private void ProjectResidualMean()
    {
        float mean = Dot(_r, _ones) / _n0;
        if (math.abs(mean) > 0f) DispatchAxpy(_r, _ones, _r, -mean);
    }

    // ------------------------------------------------------------------ solve
    private int Solve(StringBuilder log)
    {
        DispatchZero(_sol, _n0);
        DispatchCopy(_rhs, _r);
        float bnorm = math.sqrt(Dot(_rhs, _rhs));
        if (bnorm == 0f)
        {
            log.AppendLine("[GPU3D] MGPCG 0 iters -> zero RHS, CONVERGED");
            return 0;
        }

        ZeroAllLevels();
        DispatchCopy(_rhs, _bBufs[0]);
        RunCycle();
        DispatchCopy(_xBufs[0], _p);
        float rz = Dot(_r, _xBufs[0]);

        log.AppendLine($"[GPU3D] |b|={bnorm:F3}, tol={tolerance:E1}, meanProjection={projectResidualMean}");
        int used = 0;
        float rel = 1f;
        float lastBeta = 0f;
        for (int it = 0; it < maxIterations; it++)
        {
            long tIter = Now();
            DispatchMatVec(_p, _ap);
            float pAp = Dot(_p, _ap);
            if (!(pAp > 0f) || !(rz > 0f) || !math.isfinite(pAp) || !math.isfinite(rz))
            {
                log.AppendLine($"    [warn] stopped before invalid PCG step: rz={rz:E3}, pAp={pAp:E3}");
                break;
            }
            float alpha = rz / pAp;
            if (!math.isfinite(alpha)) break;

            DispatchAxpy(_sol, _p, _solTmp, alpha);
            (_sol, _solTmp) = (_solTmp, _sol);

            DispatchResidual(_sol, _rhs, _r);
            float rs = Dot(_r, _r);
            rel = math.sqrt(rs) / bnorm;
            used = it + 1;

            if (logEachIteration)
                log.AppendLine($"    iter {used,2}: rel={rel:E3} rz={rz:E2} pAp={pAp:E2} " +
                               $"alpha={alpha:E2} beta={lastBeta:F3}  ({Ms(tIter):F2} ms)");
            if (rel <= tolerance || !math.isfinite(rel) || it + 1 == maxIterations) break;

            if (_projectionProbe || projectResidualMean) ProjectResidualMean();
            DispatchCopy(_r, _bBufs[0]);
            ZeroAllLevels();
            RunCycle();
            float rzNew = Dot(_r, _xBufs[0]);
            float beta = rzNew / rz;
            if (!(beta > 0f) || !math.isfinite(beta))
            {
                log.AppendLine($"    [warn] invalid PCG beta={beta:E3}");
                break;
            }
            lastBeta = beta;
            DispatchAxpy(_xBufs[0], _p, _pTmp, beta);
            (_p, _pTmp) = (_pTmp, _p);
            rz = rzNew;
        }

        log.AppendLine($"[GPU3D] MGPCG {used} iters -> rel {rel:E3} " +
                       $"{(rel <= tolerance ? "CONVERGED" : "NOT CONVERGED")}");
        return used;
    }
}
