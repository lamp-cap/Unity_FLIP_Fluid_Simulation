using System.Text;
using Unity.Mathematics;
using UnityEngine;

/// <summary>
/// First 3D adaptive-band milestone with the PF two-phase initialisation:
/// water below a flat interface, air above, a particle band around it ->
/// P2G -> block allocation (0/1/2) -> MultiresMatrix3DGPU.
///
/// Mirrors PhaseFieldFLIP's InitLevel semantics: the phase is defined per
/// fine cell (water = rho 1000, air = rho 1), so BOTH phases stay allocated;
/// only the resolution adapts. The interface is placed inside a level-0
/// block row (72 = middle of block row 4), so mixed cross-level patches must
/// stay 0. Particles are fixed (no G2P, no advection) and live in a band of
/// +/- bandHalf cells around the interface.
///
/// Scale: gridWidth=8 blocks of 16 cells -> 128^3 fine grid. Pool 3M.
/// </summary>
public class AdaptiveBand3DTest : MonoBehaviour
{
    [Header("Solver")]
    public MultiresMatrix3DGPU solver;

    [Header("Scale (must match the solver)")]
    public int gridWidth = 8;
    public int baseBlockWidth = 16;
    public int pyramidLevels = 5;
    public int restLevel = 2;

    [Header("Two-phase initialisation")]
    [Tooltip("Water below this fine y, air above. Must sit inside a level-0 block row.")]
    public int interfaceY = 72;
    [Tooltip("Half thickness of the particle band (fine cells, both phases).")]
    public int bandHalf = 6;
    public int slabInset = 16;       // inset from the x/z walls (fine cells)
    public int particlesPerCell = 8; // must be a perfect cube (8 -> 2x2x2)
    public int particleCapacity = 3_000_000;
    [Tooltip("d vx/dx = d vz/dz of the imposed velocity field; -y is free fall.")]
    public float strain = 0.02f;

    // Pinned so the test does not inherit whatever the scene serialized.
    // F/μ-cycles compose two symmetric coarse solves, and that composition is
    // NOT symmetric, so CG (which needs a symmetric M^-1) can lose conjugacy
    // and diverge once the residual gets small. Keep V-cycle for CG runs.
    [Header("Solver settings")]
    public bool fCycle = false;
    [Range(1, 3)] public int cycleMu = 1;
    [Range(0.5f, 1.5f)] public float omega = 1f;
    public int sweeps = 3;
    public float tolerance = 1e-4f;
    public int maxIterations = 30;

    private float3[] _pos;
    private float3[] _vel;

    private int FineRes => gridWidth * baseBlockWidth;
    private int BlockCount => gridWidth * gridWidth * gridWidth;
    private static int BlockIndex(int bx, int by, int bz, int gw) => bx + gw * (by + gw * bz);

    [ContextMenu("Run Allocation + P2G + Solve")]
    public void Run()
    {
        if (solver == null)
        {
            Debug.LogError("[Band3D] assign the solver component");
            return;
        }

        int fine = FineRes;
        int fineCells = fine * fine * fine;
        var log = new StringBuilder(8 << 10);
        log.AppendLine($"[Band3D] scale {gridWidth}^3 blocks x {baseBlockWidth} = {fine}^3 fine cells, " +
                       $"pool {particleCapacity}");

        // ------------------------------------------------ two-phase state + band
        var water = BuildWaterMask(fine);
        var sdf = BuildSdf(fine);
        int bandCells = CountBandCells(sdf);
        BuildBand(fine, sdf, out int count);
        log.AppendLine($"[Band3D] two-phase init: water y<{interfaceY} (block row " +
                       $"{interfaceY / baseBlockWidth}), water cells {interfaceY * fine * fine}/{fineCells}");
        log.AppendLine($"[Band3D] SDF band (d<{bandHalf}): {bandCells} cells, " +
                       $"particles {count}, x/z=[{slabInset},{fine - slabInset})");

        // -------------------------------------------------------- block levels
        var levels = AssignLevels(fine, sdf, out int[] levelCounts);
        log.AppendLine($"[Band3D] levels from SDF band: L0={levelCounts[0]} L1={levelCounts[1]} " +
                       $"coarse={levelCounts[2]}, blocks={levels.Length}");
        log.AppendLine($"[Band3D] L0 coverage: particles outside L0 = {CountParticlesOutsideL0(levels, count)}");
        LogExpectedCells(levels, log);

        // ----------------------------------------------------------------- P2G
        var velGrid = ParticleToGrid(fine, count, out int wetCells);
        log.AppendLine($"[Band3D] P2G covered cells {wetCells} / {fineCells}, " +
                       $"div mean/max {DivergenceStats(velGrid, fine, out float maxDiv):E3}/{maxDiv:E3}");

        // --------------------------------------------------------------- solve
        solver.gridWidth = gridWidth;
        solver.baseBlockWidth = baseBlockWidth;
        solver.pyramidLevels = pyramidLevels;
        solver.restLevel = restLevel;
        solver.externalBlockLevel = levels;
        solver.externalVelocity = velGrid;
        solver.externalWater = water;
        solver.externalSinglePhase = false;
        solver.fCycle = fCycle;
        solver.cycleMu = cycleMu;
        solver.omega = omega;
        solver.sweepsLevel0 = sweeps;
        solver.sweepsCoarse = sweeps;
        solver.tolerance = tolerance;
        solver.maxIterations = maxIterations;
        log.AppendLine($"[Band3D] solver: {(fCycle ? "F" : cycleMu <= 1 ? "V" : "mu" + cycleMu)} " +
                       $"omega={omega:F2} sweeps={sweeps} tol={tolerance:E0}");

        log.AppendLine("[Band3D] handing the layout + P2G velocity to MultiresMatrix3DGPU");
        Debug.Log(log.ToString());
        solver.RunGpuBuildAndSolve();
    }

    // Discrete distance to the interface, mirroring the adaptive solver's
    // ComputeCellSDFJob: seed cells that have a 6-neighbour in the other
    // phase at 0, then propagate min(neighbour)+1 with forward/backward
    // sweeps along each axis. This is the field the band (and therefore the
    // level-0 blocks) is derived from, so L0 always encloses the particles.
    private float[] BuildSdf(int fine)
    {
        int cells = fine * fine * fine;
        const float Far = 1e6f;
        var sdf = new float[cells];
        for (int i = 0; i < cells; i++) sdf[i] = Far;

        int Idx(int x, int y, int z) => x + fine * (y + fine * z);
        bool Water(int y) => y + 0.5f < interfaceY;

        for (int z = 0; z < fine; z++)
        for (int y = 0; y < fine; y++)
        {
            bool w = Water(y);
            bool iface = (y > 0 && Water(y - 1) != w) || (y + 1 < fine && Water(y + 1) != w);
            if (!iface) continue;
            for (int x = 0; x < fine; x++) sdf[Idx(x, y, z)] = 0f;
        }

        for (int axis = 0; axis < 3; axis++)
        for (int dir = 0; dir < 2; dir++)
        {
            for (int z = 0; z < fine; z++)
            for (int y = 0; y < fine; y++)
            for (int x = 0; x < fine; x++)
            {
                int cx = dir == 0 ? x : fine - 1 - x;
                int cy = dir == 0 ? y : fine - 1 - y;
                int cz = dir == 0 ? z : fine - 1 - z;
                int nx = cx, ny = cy, nz = cz;
                if (axis == 0) nx += dir == 0 ? -1 : 1;
                else if (axis == 1) ny += dir == 0 ? -1 : 1;
                else nz += dir == 0 ? -1 : 1;
                if (nx < 0 || ny < 0 || nz < 0 || nx >= fine || ny >= fine || nz >= fine) continue;
                float v = sdf[Idx(nx, ny, nz)] + 1f;
                int i = Idx(cx, cy, cz);
                if (v < sdf[i]) sdf[i] = v;
            }
        }
        return sdf;
    }

    private int CountBandCells(float[] sdf)
    {
        int n = 0;
        for (int i = 0; i < sdf.Length; i++)
            if (sdf[i] < bandHalf) n++;
        return n;
    }

    // Fixed 3M-capacity pool, only the band entries are written. Cells are
    // selected by the SDF (both phases), as in PF's resampled band.
    private void BuildBand(int fine, float[] sdf, out int count)
    {
        _pos ??= new float3[particleCapacity];
        _vel ??= new float3[particleCapacity];

        int perAxis = Mathf.Max(1, Mathf.RoundToInt(Mathf.Pow(particlesPerCell, 1f / 3f)));
        int x0 = slabInset, x1 = fine - slabInset;
        float mid = fine * 0.5f;

        count = 0;
        for (int z = x0; z < x1; z++)
        for (int y = 0; y < fine; y++)
        for (int x = x0; x < x1; x++)
        {
            if (sdf[x + fine * (y + fine * z)] >= bandHalf) continue;
            for (int k = 0; k < perAxis; k++)
            for (int j = 0; j < perAxis; j++)
            for (int i = 0; i < perAxis; i++)
            {
                if (count >= particleCapacity) goto done;
                var p = new float3(
                    x + (i + 0.5f) / perAxis,
                    y + (j + 0.5f) / perAxis,
                    z + (k + 0.5f) / perAxis);
                _pos[count] = p;
                _vel[count] = new float3(strain * (p.x - mid), -1f, strain * (p.z - mid));
                count++;
            }
        }
        done: ;
    }

    // Per-fine-cell phase mask, the same convention as PhaseFieldFLIP's
    // InitLevel: a cell is water when its centre lies below the interface.
    private bool[] BuildWaterMask(int fine)
    {
        var water = new bool[fine * fine * fine];
        for (int z = 0; z < fine; z++)
        for (int y = 0; y < fine; y++)
        {
            bool w = y + 0.5f < interfaceY;
            int row = y * fine + z * fine * fine;
            for (int x = 0; x < fine; x++) water[row + x] = w;
        }
        return water;
    }

    // level 0: any cell of the block lies inside the SDF band, so every
    // particle cell (they are only spawned in the band) is guaranteed to be
    // covered by a level-0 block; level 1: any 26-neighbour of a level-0
    // block; everything else is the coarse rest.
    private int[] AssignLevels(int fine, float[] sdf, out int[] levelCounts)
    {
        int gw = gridWidth;
        int bw = baseBlockWidth;

        var levels = new int[BlockCount];
        for (int i = 0; i < levels.Length; i++) levels[i] = restLevel;

        for (int bz = 0; bz < gw; bz++)
        for (int by = 0; by < gw; by++)
        for (int bx = 0; bx < gw; bx++)
        {
            bool inBand = false;
            for (int z = bz * bw; z < (bz + 1) * bw && !inBand; z++)
            for (int y = by * bw; y < (by + 1) * bw && !inBand; y++)
            for (int x = bx * bw; x < (bx + 1) * bw; x++)
            {
                if (sdf[x + fine * (y + fine * z)] < bandHalf)
                {
                    inBand = true;
                    break;
                }
            }
            if (inBand) levels[BlockIndex(bx, by, bz, gw)] = 0;
        }

        for (int bz = 0; bz < gw; bz++)
        for (int by = 0; by < gw; by++)
        for (int bx = 0; bx < gw; bx++)
        {
            if (levels[BlockIndex(bx, by, bz, gw)] == 0) continue;
            bool near = false;
            for (int dz = -1; dz <= 1 && !near; dz++)
            for (int dy = -1; dy <= 1 && !near; dy++)
            for (int dx = -1; dx <= 1 && !near; dx++)
            {
                int nx = bx + dx, ny = by + dy, nz = bz + dz;
                if (nx < 0 || ny < 0 || nz < 0 || nx >= gw || ny >= gw || nz >= gw) continue;
                if (levels[BlockIndex(nx, ny, nz, gw)] == 0) near = true;
            }
            if (near) levels[BlockIndex(bx, by, bz, gw)] = 1;
        }

        levelCounts = new int[3];
        for (int i = 0; i < levels.Length; i++)
        {
            if (levels[i] <= 0) levelCounts[0]++;
            else if (levels[i] == 1) levelCounts[1]++;
            else levelCounts[2]++;
        }
        return levels;
    }

    // The contract this milestone checks: every particle lives in a level-0
    // block (the band is inside L0 by construction).
    private int CountParticlesOutsideL0(int[] levels, int count)
    {
        int outside = 0;
        for (int p = 0; p < count; p++)
        {
            int3 c = (int3)math.floor(_pos[p]);
            int3 b = c / baseBlockWidth;
            if (levels[BlockIndex(b.x, b.y, b.z, gridWidth)] != 0) outside++;
        }
        return outside;
    }

    // What the solver's pyramid should hold for this layout (widths are
    // baseBlockWidth >> max(p, level)).
    private void LogExpectedCells(int[] levels, StringBuilder log)
    {
        var totals = new int[pyramidLevels];
        for (int p = 0; p < pyramidLevels; p++)
        {
            long total = 0;
            for (int b = 0; b < levels.Length; b++)
            {
                int l = math.max(p, levels[b]);
                int w = baseBlockWidth >> l;
                total += (long)w * w * w;
            }
            totals[p] = (int)total;
        }
        log.Append($"[Band3D] expected pyramid cells:");
        for (int p = 0; p < pyramidLevels; p++) log.Append($" L{p}={totals[p]}");
        log.AppendLine();
    }

    // Quadratic 3x3x3 splat of the static particles onto cell centres.
    private float3[] ParticleToGrid(int fine, int count, out int wetCells)
    {
        int cells = fine * fine * fine;
        var sum = new float3[cells];
        var wsum = new float[cells];

        for (int p = 0; p < count; p++)
        {
            float3 pos = _pos[p];
            float3 v = _vel[p];
            int3 c = (int3)math.floor(pos);
            for (int dz = -1; dz <= 1; dz++)
            for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++)
            {
                int3 n = c + new int3(dx, dy, dz);
                if (math.any(n < 0) || math.any(n >= fine)) continue;
                float3 delta = pos - ((float3)n + 0.5f);
                float w = QuadWeight(delta.x) * QuadWeight(delta.y) * QuadWeight(delta.z);
                if (w <= 0f) continue;
                int idx = n.x + fine * (n.y + fine * n.z);
                sum[idx] += w * v;
                wsum[idx] += w;
            }
        }

        var grid = new float3[cells];
        wetCells = 0;
        for (int i = 0; i < cells; i++)
        {
            if (wsum[i] <= 1e-6f) continue;
            grid[i] = sum[i] / wsum[i];
            wetCells++;
        }
        return grid;
    }

    private static float QuadWeight(float d)
    {
        float a = math.abs(d);
        if (a < 0.5f) return 0.75f - a * a;
        if (a < 1.5f)
        {
            float t = 1.5f - a;
            return 0.5f * t * t;
        }
        return 0f;
    }

    // Mean and max |div v| (central differences, cell units) over the cells
    // the splat touched — a sanity number for the RHS handed to the solver.
    private static float DivergenceStats(float3[] grid, int fine, out float maxDiv)
    {
        double sum = 0;
        long n = 0;
        maxDiv = 0f;
        for (int z = 1; z < fine - 1; z++)
        for (int y = 1; y < fine - 1; y++)
        for (int x = 1; x < fine - 1; x++)
        {
            int i = x + fine * (y + fine * z);
            float3 c = grid[i];
            if (math.all(c == float3.zero)) continue;
            int ix = i + 1, iy = i + fine, iz = i + fine * fine;
            float div = math.abs(grid[ix].x - c.x) + math.abs(grid[iy].y - c.y) + math.abs(grid[iz].z - c.z);
            sum += div;
            n++;
            maxDiv = math.max(maxDiv, div);
        }
        return n > 0 ? (float)(sum / n) : 0f;
    }
}
