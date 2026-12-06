// Included by the MSBG solver so advection and projection share face ownership.
StructuredBuffer<int2> _AdvectionL1Info, _AdvectionL2Info;
StructuredBuffer<float3> _AdvectionL1, _AdvectionL2;
RWStructuredBuffer<float3> _RestrictedVelocity;
RWStructuredBuffer<float4> _AdvectedFlux;
float _AdvectionDt; // Fine-cell units, matching the projection fluxes.

uint AdvectionCell(int2 info, int3 corner, uint block)
{
    int3 local = (corner - BlockCoord(block) * _BaseWidth) >> info.x;
    return (uint)info.y + I3(local.x, local.y, local.z, Width(info.x));
}

float3 NativeFaceVelocity(uint index, int h)
{
    // A negative face owned by a coarse cell may hold four subface fluxes.
    // Summing and dividing by the whole face area gives its normal average.
    uint face = 3 * index;
    const float4 sum = float4(1, 1, 1, 1);
    return float3(dot(_FaceFluxR[face], sum), dot(_FaceFluxR[face + 1], sum),
                  dot(_FaceFluxR[face + 2], sum)) / (h * h);
}

void RestrictMACVelocity(uint block, uint lane, bool fromNative)
{
    int2 dst = _InfoC[block];
    int2 src = fromNative ? _Info[block] : _AdvectionL1Info[block];
    uint width = Width(dst.x);
    int h = 1 << dst.x;
    int childH = 1 << src.x;
    for (uint i = lane; i < width * width * width; i += 64)
    {
        int3 origin = CellOrigin(block, i, width, h);
        float3 value = 0;
        if (src.x == dst.x)
        {
            uint index = (uint)src.y + i;
            if (fromNative) value = NativeFaceVelocity(index, h);
            else value = _AdvectionL1[index];
        }
        else
        {
            // 2:1 MAC restriction: average the four coplanar child faces.
            // Along the normal the child starts exactly on the parent face.
            [unroll]
            for (int axis = 0; axis < 3; axis++)
            {
                [unroll]
                for (int tap = 0; tap < 4; tap++)
                {
                    int3 corner = SubfaceCorner(origin, (axis + 1) % 3, (axis + 2) % 3, tap, childH);
                    uint index = AdvectionCell(src, corner, block);
                    float child;
                    if (fromNative) child = NativeFaceVelocity(index, childH)[axis];
                    else child = _AdvectionL1[index][axis];
                    value[axis] += child * 0.25;
                }
            }
        }
        _RestrictedVelocity[(uint)dst.y + i] = value;
    }
}

[numthreads(64, 1, 1)]
void RestrictMACToL1(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    RestrictMACVelocity(gid.x, gi, true);
}

[numthreads(64, 1, 1)]
void RestrictMACToL2(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    RestrictMACVelocity(gid.x, gi, false);
}

// Sample one MAC lattice. Ignore taps in blocks that are coarser than this
// lattice and renormalize the remaining weights. The coarse reconstruction
// takes over at the interface. No coarse value is injected into fine taps.
float InterpolateMAC(float3 pos, int axis, int level)
{
    int h = 1 << level;
    int domain = _GridW * _BaseWidth;
    float3 offset = 0.5;
    offset[axis] = 0;
    float3 uv = pos / h - offset;
    int3 baseTap = (int3)floor(uv);
    float3 f = frac(uv);
    float value = 0;
    float weightSum = 0;
    [unroll]
    for (int tap = 0; tap < 8; tap++)
    {
        int3 delta = int3(tap & 1, (tap >> 1) & 1, tap >> 2);
        float3 w = lerp(1 - f, f, (float3)delta);
        float weight = w.x * w.y * w.z;
        int3 corner = (baseTap + delta) * h;
        if (corner[axis] <= 0 || corner[axis] >= domain)
        {
            weightSum += weight; // Closed wall: zero normal velocity.
            continue;
        }
        corner = clamp(corner, 0, domain - h);
        int3 bc = corner / _BaseWidth;
        uint block = BlockIdx(bc.x, bc.y, bc.z);
        int2 info = _Info[block];
        if (level == 1) info = _AdvectionL1Info[block];
        if (level == 2) info = _AdvectionL2Info[block];
        if (info.x != level) continue;
        uint index = AdvectionCell(info, corner, block);
        float v;
        if (level == 0) v = _FaceFluxR[3 * index + axis].x; // Unit L0 face area.
        else if (level == 1) v = _AdvectionL1[index][axis];
        else v = _AdvectionL2[index][axis];
        weightSum += weight;
        value += weight * v;
    }
    return weightSum > 1e-6 ? value / weightSum : 0.0;
}

// Build one blend for the three staggered components using the union of
// their stencil footprints. A one-cell transition on the fine side yields
// the same coarse reconstruction when approaching the seam from either side.
float3 SampleAdaptiveMAC(float3 pos, inout uint seamMask)
{
    int domain = _GridW * _BaseWidth;
    pos = clamp(pos, 0.0, (float)domain);
    int3 cell = min((int3)pos, domain - 1);
    int3 home = cell / _BaseWidth;
    int level = _Info[BlockIdx(home.x, home.y, home.z)].x;
    float h = (float)(1 << level);
    float coarseWeight = 0;
    int coarseLevel = level;
    if (level < 2)
    {
        int3 lo = max((int3)floor((pos - h) / _BaseWidth), 0);
        int3 hi = min((int3)floor((pos + h) / _BaseWidth), _GridW - 1);
        if (any(lo != hi))
        {
            for (int z = lo.z; z <= hi.z; z++)
            for (int y = lo.y; y <= hi.y; y++)
            for (int x = lo.x; x <= hi.x; x++)
            {
                int adjacent = _Info[BlockIdx(x, y, z)].x;
                if (adjacent <= level) continue;
                float3 lower = float3(x, y, z) * _BaseWidth;
                float3 outside = max(max(lower - pos, pos - (lower + _BaseWidth)), 0);
                // L-infinity distance matches the box support of the stencil.
                float distance = max(outside.x, max(outside.y, outside.z));
                coarseWeight = max(coarseWeight, saturate(1 - distance / h));
                coarseLevel = max(coarseLevel, adjacent);
            }
        }
    }

    if (coarseWeight <= 0)
        return float3(InterpolateMAC(pos, 0, level), InterpolateMAC(pos, 1, level), InterpolateMAC(pos, 2, level));

    seamMask |= 1u << level;
    float3 coarse = float3(InterpolateMAC(pos, 0, coarseLevel), InterpolateMAC(pos, 1, coarseLevel),
                           InterpolateMAC(pos, 2, coarseLevel));
    if (coarseWeight >= 1) return coarse;
    float3 fine = float3(InterpolateMAC(pos, 0, level), InterpolateMAC(pos, 1, level), InterpolateMAC(pos, 2, level));
    return lerp(fine, coarse, coarseWeight);
}

[numthreads(64, 1, 1)]
void AdvectGridFlux(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    int2 info = _Info[gid.x];
    int h = 1 << info.x;
    uint width = Width(info.x);
    for (uint i = gi; i < width * width * width; i += 64)
    {
        int3 origin = CellOrigin(gid.x, i, width, h);
        uint index = (uint)info.y + i;
        uint seams = 0;
        uint invalid = 0;
        float maxChange = 0;
        float maxSpeed = 0;
        [unroll]
        for (int axis = 0; axis < 3; axis++)
        {
            float4 flux = 0;
            if (origin[axis] > 0)
            {
                int3 across = origin;
                across[axis]--;
                int3 neighborOrigin;
                int neighborH;
                LocateProjectionCell(across, neighborOrigin, neighborH);
                int step = min(h, neighborH);
                int taps = neighborH < h ? 4 : 1;
                int t0 = (axis + 1) % 3, t1 = (axis + 2) % 3;
                for (int tap = 0; tap < taps; tap++)
                {
                    float3 face = SubfaceCorner(origin, t0, t1, tap, step);
                    face[t0] += 0.5 * step;
                    face[t1] += 0.5 * step;
                    float3 k1 = SampleAdaptiveMAC(face, seams);
                    float3 k2 = SampleAdaptiveMAC(face - 0.5 * _AdvectionDt * k1, seams);
                    float speed = SampleAdaptiveMAC(face - _AdvectionDt * k2, seams)[axis];
                    if (!isfinite(speed) || !all(isfinite(k1)) || !all(isfinite(k2))) invalid++;
                    float area = step * step;
                    maxSpeed = max(maxSpeed, abs(speed));
                    maxChange = max(maxChange, abs(speed - _FaceFluxR[3 * index + axis][tap] / area));
                    flux[tap] = speed * area;
                }
            }
            _AdvectedFlux[3 * index + axis] = flux;
        }
        _FluxStats[index] = float4(maxChange, maxSpeed, seams, invalid);
    }
}
