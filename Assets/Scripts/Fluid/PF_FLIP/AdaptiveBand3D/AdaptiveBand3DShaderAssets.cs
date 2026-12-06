using UnityEngine;

// A Resources asset holds references so the same shaders can be loaded in
// edit mode and in player builds while staying beside their existing users.
internal sealed class AdaptiveBand3DShaderAssets : ScriptableObject
{
    public ComputeShader initialization;
    public ComputeShader countingSort;
    public ComputeShader resampleParticles;
    public ComputeShader jumpFlood;
    public ComputeShader splatParticleToGrid;
    public ComputeShader pressureProjection;
    public ComputeShader blockLayout;
    public ComputeShader gridToParticle;
    public ComputeShader advection;
    public Shader particleRendering;
}
