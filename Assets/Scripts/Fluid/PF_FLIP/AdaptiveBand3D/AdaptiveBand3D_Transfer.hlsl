#ifndef ADAPTIVE_BAND_3D_TRANSFER
#define ADAPTIVE_BAND_3D_TRANSFER

#include "../PF_FlipUtils.hlsl"

int _GridW;
int _BlockW;
StructuredBuffer<int2> _GridInfos;
StructuredBuffer<float3> _FineVelocity;

int2 FineBlockInfo(int3 cell)
{
    int3 block = cell / _BlockW;
    return _GridInfos[block.x + _GridW * (block.y + _GridW * block.z)];
}

float ReadFineFace(int3 cell, uint axis, inout bool covered)
{
    cell = clamp(cell, 0, _GridSize - 1);
    int2 info = FineBlockInfo(cell);
    if (info.x != 0)
    {
        covered = false;
        return 0.0;
    }

    int3 local = cell % _BlockW;
    int index = info.y + local.x + _BlockW * (local.y + _BlockW * local.z);
    return _FineVelocity[index][axis];
}

float3 SampleFineVelocity(float3 pos, inout bool covered)
{
    float3 velocity = 0;
    [unroll]
    for (uint axis = 0; axis < 3; axis++)
    {
        float3 offset = 0.5;
        offset[axis] = 0.0;
        float3 uv = pos * _InvCellSize - offset;
        int3 baseCell = (int3)floor(uv);
        float3 f = frac(uv);
        [unroll]
        for (int z = 0; z < 2; z++)
        [unroll]
        for (int y = 0; y < 2; y++)
        [unroll]
        for (int x = 0; x < 2; x++)
        {
            float3 w = lerp(1 - f, f, float3(x, y, z));
            float tap = ReadFineFace(baseCell + int3(x, y, z), axis, covered);
            velocity[axis] += w.x * w.y * w.z * tap;
        }
    }
    return velocity;
}

StructuredBuffer<uint> _CounterR;
RWStructuredBuffer<Particle> _ParticlesW;

// uint diagnostics: uncovered G2P/P2G stencils, max velocity error,
// uncovered RK2 stencils, minimum and maximum particle y after advection.
RWStructuredBuffer<uint> _DropStats;

#endif
