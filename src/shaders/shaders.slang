// Draws each star as one point sprite.

struct Camera
{
    float4x4 horizontalFromEquatorial; // changes with time and location
    float4x4 clipFromHorizontal;       // changes with where you look
};

[[vk::binding(0, 0)]]
ConstantBuffer<Camera> camera;

// Per-vertex data; must match StarVertex in sky.hpp.
struct VertexInput
{
    [[vk::location(0)]] float3 direction;
    [[vk::location(1)]] float magnitude;
    [[vk::location(2)]] float3 color;
};

struct VertexOutput
{
    float4 position : SV_Position;
    float pointSize : SV_PointSize;
    float3 color;
};

[shader("vertex")]
VertexOutput vertMain(VertexInput input)
{
    VertexOutput output;

    float3 local = mul(camera.horizontalFromEquatorial, float4(input.direction, 1.0)).xyz;
    output.position = mul(camera.clipFromHorizontal, float4(local, 1.0));
    if (local.z < 0.0)
    {
        output.position = float4(0.0, 0.0, 2.0, 1.0); // below the horizon: clip it
    }

    // Brighter stars (lower magnitude) are drawn larger and more intense.
    output.pointSize = clamp(8.0 - input.magnitude, 2.5, 9.0);
    output.color = input.color * clamp(1.0 - (input.magnitude - 1.0) * 0.16, 0.12, 1.0);
    return output;
}

[shader("fragment")]
float4 fragMain(float3 color, float2 pointCoord : SV_PointCoord) : SV_Target
{
    // Turn the square point into a soft round dot.
    float falloff = 1.0 - smoothstep(0.2, 0.5, length(pointCoord - 0.5));
    return float4(color * falloff, 1.0);
}
