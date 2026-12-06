using System;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;
#if UNITY_EDITOR
using UnityEditor;
#endif

public partial class AdaptiveBand3DGPU
{
    private const int FixedLayers = 3;
    private const float FixedDt = 1f / 60f;
    private int FixedParticleCount => 2 * FixedLayers * 8 * FineRes * FineRes;
    private ComputeBuffer _fixedCoverage;
    private FixedSeries _fixedSeries;

    private sealed class FixedSeries : IDisposable
    {
        public MultiresMatrix3DGPU Solver;
        public int Step, Steps, Count, Pic, Advect, InterfaceCheck;
        public float GravityStep, MaxTravel, MaxRelativeDivergence;
        public ComputeBuffer Stats;
        public readonly uint[] Readback = new uint[16];
        public void Dispose()
        {
            Stats?.Dispose();
            if (Solver != null) Solver.EndFixedLayoutSeries();
        }
    }

    [ContextMenu("Run Fixed Layout Two-Phase Series")]
    public void RunFixedLayoutSeries()
    {
        if (!ValidateSetup(RunMode.FixedSeries)) return;
        if (solver.solver == null || pyramidLevels < 3 || pyramidLevels > 8 ||
            (baseBlockWidth >> (pyramidLevels - 1)) == 0 || gridWidth * (baseBlockWidth >> (pyramidLevels - 1)) > 8 ||
            particlePool < FixedParticleCount || band <= 3f || fixedLayoutSteps < 1 || !math.isfinite(fixedLayoutGravity))
        {
            Debug.LogError("[Band3D fixed series] need a solver, valid pyramid, full three-layer band, and positive step count", this);
            return;
        }

        ReleaseBuffers();
        Initialize(RunMode.FixedSeries);
        _counterBuffer.GetData(_particleCount);
        if (_particleCount[0] != FixedParticleCount)
        {
            Debug.LogError($"[Band3D fixed series] initialized {_particleCount[0]} particles, expected {FixedParticleCount}", this);
            ReleaseBuffers();
            return;
        }

        var cmd = CommandBufferPool.Get("Band3D-FixedLayout");
        try
        {
            BlockLevels(cmd, StencilHalo);
            BuildFineBlockInfo(cmd);
            Graphics.ExecuteCommandBuffer(cmd);
        }
        finally { CommandBufferPool.Release(cmd); }
        var levels = new int[Blocks];
        _blockLevels.GetData(levels);
        int l0 = Array.FindAll(levels, l => l == 0).Length;
        int l1 = Array.FindAll(levels, l => l == 1).Length;
        int l2 = levels.Length - l0 - l1;
        if (l0 == 0 || l1 == 0 || l2 == 0)
        {
            Debug.LogError("[Band3D fixed series] the test needs blocks on all three levels", this);
            ReleaseBuffers();
            return;
        }

        ConfigurePressureSolver();
        if (!solver.BeginFixedLayoutSeries(levels, _gridPhase.Data, out string error))
        {
            Debug.LogError("[Band3D fixed series] " + error, this);
            ReleaseBuffers();
            return;
        }
        var state = _fixedSeries = new FixedSeries { Solver = solver };
        state.Steps = fixedLayoutSteps;
        state.Count = FixedParticleCount;
        state.GravityStep = fixedLayoutGravity * FixedDt;
        state.Pic = g2pCs.FindKernel("ProjectedPIC");
        state.Advect = advectionCs.FindKernel("AdvectProjectedParticles");
        state.InterfaceCheck = g2pCs.FindKernel("CheckInterfaceCoverage");
        state.Stats = new ComputeBuffer(state.Readback.Length, sizeof(uint));
        _fixedCoverage = new ComputeBuffer(l0 * baseBlockWidth * baseBlockWidth * baseBlockWidth, sizeof(uint));
        Debug.Log($"[Band3D fixed series] x={FineRes / 2}, left=water, right=air, 3 layers/side, 8 particles/cell; " +
            $"particles={state.Count}, L0/L1/L2={l0}/{l1}/{l2}, steps={state.Steps}, dt={FixedDt:F5}", this);
#if UNITY_EDITOR
        if (!Application.isPlaying)
        {
            if (Application.isBatchMode)
                while (_fixedSeries != null) StepFixedLayoutSeries();
            else
            {
                _nextEditorDropStep = EditorApplication.timeSinceStartup;
                EditorApplication.update += StepEditorFixedSeries;
                SceneView.RepaintAll();
            }
        }
#endif
    }

#if UNITY_EDITOR
    private void StepEditorFixedSeries()
    {
        if (!isActiveAndEnabled || EditorApplication.isPlayingOrWillChangePlaymode)
        {
            EndFixedLayoutSeries();
            return;
        }
        double now = EditorApplication.timeSinceStartup;
        if (pauseSimulation || now < _nextEditorDropStep) return;
        _nextEditorDropStep = now + FixedDt;
        StepFixedLayoutSeries();
        SceneView.RepaintAll();
    }
#endif

    private void StepFixedLayoutSeries()
    {
        var state = _fixedSeries;
        if (state == null) return;
        Array.Clear(state.Readback, 0, state.Readback.Length);
        state.Stats.SetData(state.Readback);
        var cmd = CommandBufferPool.Get("Band3D-FixedSeries");
        try
        {
            BuildLut(cmd);
            RebuildInterface(cmd);
            SetParams(cmd, g2pCs);
            cmd.SetComputeIntParam(g2pCs, "_GridW", gridWidth);
            cmd.SetComputeIntParam(g2pCs, "_BlockW", baseBlockWidth);
            cmd.SetComputeTextureParam(g2pCs, state.InterfaceCheck, "_GridPhaseR", _gridPhase);
            cmd.SetComputeBufferParam(g2pCs, state.InterfaceCheck, "_GridInfos", _fineBlockInfos);
            cmd.SetComputeBufferParam(g2pCs, state.InterfaceCheck, "_DropStats", state.Stats);
            DispatchGrid(cmd, g2pCs, state.InterfaceCheck);
            ParticleToGrid(cmd, packedFine: true);
            Graphics.ExecuteCommandBuffer(cmd);
            cmd.Clear();
            state.Stats.GetData(state.Readback);
            if (state.Readback[5] == 0 || state.Readback[6] != 0)
            {
                FailFixedLayout($"interface faces={state.Readback[5]}, outside L0={state.Readback[6]}");
                return;
            }

            if (state.Solver == null || !state.Solver.RunFixedProjectionFrame(_gridPhase.Data, _fineBlockInfos,
                _fineVelocity.Data, _fixedCoverage, FixedDt, state.GravityStep, out var grid))
            {
                FailFixedLayout("pressure projection or grid advection failed (see solver diagnostics)");
                return;
            }
            SetFineTransferParams(cmd, g2pCs, state.Pic);
            cmd.SetComputeBufferParam(g2pCs, state.Pic, "_ProjectedPICStats", state.Stats);
            cmd.DispatchCompute(g2pCs, state.Pic, DivRoundUp(state.Count, 128), 1, 1);
            SetFineTransferParams(cmd, advectionCs, state.Advect);
            cmd.SetComputeFloatParam(advectionCs, "_DeltaTime", FixedDt);
            cmd.SetComputeIntParam(advectionCs, "_AdvectionStatsOffset", 7);
            cmd.SetComputeBufferParam(advectionCs, state.Advect, "_ParticleAdvectionStats", state.Stats);
            cmd.DispatchCompute(advectionCs, state.Advect, DivRoundUp(state.Count, 128), 1, 1);
            PrepareParticleRendering(cmd);
            Graphics.ExecuteCommandBuffer(cmd);
            state.Stats.GetData(state.Readback);
            var s = state.Readback;
            if (s[0] != state.Count || s[1] != 0 || s[2] != 0 || s[7] != state.Count || s[8] != 0 || s[9] != 0)
            {
                FailFixedLayout($"PIC={s[0]}/{state.Count}, stencil/invalid={s[1]}/{s[2]}; RK2={s[7]}/{state.Count}, stencil/invalid={s[8]}/{s[9]}");
                return;
            }
            state.Step++;
            float travel = math.asfloat(s[11]);
            state.MaxTravel = math.max(state.MaxTravel, travel);
            state.MaxRelativeDivergence = math.max(state.MaxRelativeDivergence, grid.After / math.max(grid.Before, 1e-8f));
            if (state.Step == 1 || state.Step % 5 == 0 || state.Step == state.Steps)
                Debug.Log($"[Band3D fixed series] step {state.Step}/{state.Steps}: div={grid.Before:E3}->{grid.After:E3}, " +
                    $"retained faces={grid.RetainedFaces}, seam cells={grid.Seam01}/{grid.Seam12}, iters={grid.Iterations}, " +
                    $"particle max speed={math.asfloat(s[3]):E3}, max packed travel={travel:E3}, L0 misses=0", this);
            if (state.Step == state.Steps)
            {
                Debug.Log($"[Band3D fixed series] PASS {state.Step}/{state.Steps}: particles={state.Count}, " +
                    $"worst relative post-div={state.MaxRelativeDivergence:E3}, max per-step particle travel={state.MaxTravel:E3}", this);
                EndFixedLayoutSeries();
            }
        }
        catch (Exception ex)
        {
            EndFixedLayoutSeries();
            Debug.LogException(ex, this);
        }
        finally { CommandBufferPool.Release(cmd); }
    }

    private void FailFixedLayout(string reason)
    {
        Debug.LogError($"[Band3D fixed series] FAILED step {_fixedSeries.Step + 1}: {reason}", this);
        EndFixedLayoutSeries();
    }

    private void EndFixedLayoutSeries()
    {
#if UNITY_EDITOR
        EditorApplication.update -= StepEditorFixedSeries;
#endif
        _fixedSeries?.Dispose();
        _fixedSeries = null;
        _fixedCoverage?.Dispose();
        _fixedCoverage = null;
    }
}
