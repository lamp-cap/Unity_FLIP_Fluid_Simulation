using System;
using System.Text;
using Unity.Mathematics;
using UnityEngine;

public partial class MultiresMatrix3DGPU
{
    internal struct FixedFrameStats
    {
        public float Before, After;
        public int RetainedFaces, Seam01, Seam12, Iterations;
    }

    private FixedGrid _fixedGrid;

    private sealed class FixedGrid : IDisposable
    {
        public int Step;
        public ComputeBuffer Flux, History, Stats, L1, L2;
        public float4[] Host;
        public void Dispose()
        {
            Flux?.Dispose(); History?.Dispose(); Stats?.Dispose();
            L1?.Dispose(); L2?.Dispose();
        }
    }

    internal bool BeginFixedLayoutSeries(int[] levels, Texture phase, out string error)
    {
        var oldLevels = externalBlockLevel;
        var oldPhase = externalPhaseTex;
        _projectionProbe = true;
        externalBlockLevel = levels;
        externalPhaseTex = phase;
        bool ready = false;
        try
        {
            if (!PrepareSolve(new StringBuilder()))
            {
                error = "failed to prepare the fixed-layout pressure solver";
                return false;
            }
            var grid = _fixedGrid = new FixedGrid();
            grid.Flux = new ComputeBuffer(3 * _n0, 16);
            grid.History = new ComputeBuffer(3 * _n0, 16);
            grid.Stats = new ComputeBuffer(_n0, 16);
            grid.L1 = new ComputeBuffer(_cells[1], 12);
            grid.L2 = new ComputeBuffer(_cells[2], 12);
            grid.Host = new float4[_n0];
            ready = true;
            error = null;
            return true;
        }
        finally
        {
            externalBlockLevel = oldLevels;
            externalPhaseTex = oldPhase;
            _projectionProbe = false;
            if (!ready) ReleaseBuffers();
        }
    }

    internal void EndFixedLayoutSeries()
    {
        if (_fixedGrid != null) ReleaseBuffers();
    }

    internal bool RunFixedProjectionFrame(Texture phase, ComputeBuffer fineInfo, GraphicsBuffer velocity,
        ComputeBuffer coverage, float dt, float gravityStep, out FixedFrameStats frame)
    {
        frame = default;
        var grid = _fixedGrid;
        if (grid == null || solver == null) return false;
        var oldPhase = externalPhaseTex;
        externalPhaseTex = phase;
        _projectionProbe = true;
        try
        {
            // Topology is fixed, but particle-derived phase and mobility change.
            if (grid.Step > 0)
            {
                RunGpuCoefficients();
                if (PackedEnabled(0) && _packed?[0]?.ready == true) PackPackedCoefficients(_packed[0]);
            }
            int history = solver.FindKernel("BuildFaceFluxFromHistory");
            solver.SetFloat("_GravityStep", gravityStep);
            solver.SetInt("_HasPreviousFlux", grid.Step > 0 ? 1 : 0);
            solver.SetBuffer(history, "_Info", _infoBufs[0]);
            solver.SetBuffer(history, "_FineBlockInfos", fineInfo);
            solver.SetBuffer(history, "_FineVelocity", velocity);
            solver.SetBuffer(history, "_FineCoverage", coverage);
            solver.SetBuffer(history, "_PreviousAdvectedFlux", grid.History);
            solver.SetBuffer(history, "_FaceFlux", grid.Flux);
            solver.SetBuffer(history, "_FluxStats", grid.Stats);
            solver.Dispatch(history, Blocks, 1, 1);
            grid.Stats.GetData(grid.Host);
            foreach (var s in grid.Host) frame.RetainedFaces += (int)s.y;

            int measure = solver.FindKernel("MeasureFaceFlux");
            solver.SetBuffer(measure, "_Info", _infoBufs[0]);
            solver.SetBuffer(measure, "_FaceFluxR", grid.Flux);
            solver.SetBuffer(measure, "_FluxStats", grid.Stats);
            solver.SetBuffer(measure, "_Out", _bBufs[0]);
            solver.SetTexture(measure, "_PhaseR", phase);
            bool Measure(out float norm)
            {
                solver.Dispatch(measure, Blocks, 1, 1);
                grid.Stats.GetData(grid.Host);
                double sumSq = 0;
                double sum = 0;
                double sumFaceSpeed = 0;
                foreach (var s in grid.Host)
                {
                    if (!math.all(math.isfinite(s)) || s.w != 0)
                    {
                        Debug.LogError("[GPU3D fixed series] nonfinite flux or mixed phase at a coarse/fine face", this);
                        norm = float.NaN;
                        return false;
                    }
                    sumSq += (double)s.x * s.x;
                    sum += s.x;
                    sumFaceSpeed += s.y;
                }
                norm = (float)Math.Sqrt(sumSq);
                // Each shared face cancels in exact arithmetic. The measured
                // cell sums round at the scale of the contributing fluxes.
                double maxFaceArea = (1 << restLevel) * (1 << restLevel);
                double roundoffBudget = 6 * maxFaceArea * sumFaceSpeed * 1.1920929e-7;
                if (Math.Abs(sum) <= Math.Max(1e-4, roundoffBudget)) return true;
                Debug.LogError($"[GPU3D fixed series] net flux sum {sum:E3} exceeds roundoff budget {roundoffBudget:E3}", this);
                return false;
            }
            if (!Measure(out frame.Before)) return false;
            CopyMeanFreeRhs();
            var log = new StringBuilder();
            frame.Iterations = Solve(log);

            int apply = solver.FindKernel("ApplyPressureToFlux");
            solver.SetBuffer(apply, "_Info", _infoBufs[0]);
            solver.SetBuffer(apply, "_Coef", _coefBufs[0]);
            solver.SetBuffer(apply, "_Pressure", _sol);
            solver.SetBuffer(apply, "_FaceFlux", grid.Flux);
            solver.Dispatch(apply, Blocks, 1, 1);
            if (!Measure(out frame.After) || frame.After > math.max(1e-6f, 2 * tolerance * frame.Before))
            {
                Debug.LogError($"[GPU3D fixed series] projection did not reduce net flux enough: {frame.Before:E3}->{frame.After:E3}\n{log}", this);
                return false;
            }

            // The history has already been consumed. Write the new advected
            // flux directly to it, keeping the projected flux intact for PIC.
            AdvectGrid(grid.Flux, grid.L1, grid.L2, grid.History, grid.Stats, dt);
            grid.Stats.GetData(grid.Host);
            foreach (var s in grid.Host)
            {
                if (!math.all(math.isfinite(s)) || s.w != 0) return false;
                if (((uint)s.z & 1u) != 0) frame.Seam01++;
                if (((uint)s.z & 2u) != 0) frame.Seam12++;
            }
            int export = solver.FindKernel("ExportProjectedFineVelocity");
            solver.SetBuffer(export, "_Info", _infoBufs[0]);
            solver.SetBuffer(export, "_FineBlockInfos", fineInfo);
            solver.SetBuffer(export, "_FaceFluxR", grid.Flux);
            solver.SetBuffer(export, "_ProjectedFineVelocity", velocity);
            solver.Dispatch(export, Blocks, 1, 1);
            grid.Step++;
            return true;
        }
        finally
        {
            _projectionProbe = false;
            externalPhaseTex = oldPhase;
        }
    }
}
