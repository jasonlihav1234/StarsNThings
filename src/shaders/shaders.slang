// Stars (one point sprite each), the ground below the horizon, a ring around
// the selected star, and a compass.

struct Camera
{
    float4x4 horizontalFromEquatorial; // changes with time and location
    float4x4 clipFromHorizontal;       // changes with where you look
    float4x4 horizontalFromClip;       // inverse of the above
    float4 compass;                    // center x, center y, radius (pixels), heading (radians)
    float4 screen;                     // width and height in pixels; z = time in seconds
    float4 highlight;                  // center x, center y, ring radius (0 = no star)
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

// ---- Ground ----------------------------------------------------------------

struct GroundOutput
{
    float4 position : SV_Position;
    float2 ndc;
};

[shader("vertex")]
GroundOutput groundVert(uint index : SV_VulkanVertexID)
{
    // A single oversized triangle that covers the whole screen.
    GroundOutput output;
    output.ndc = float2((index << 1) & 2, index & 2) * 2.0 - 1.0;
    output.position = float4(output.ndc, 0.0, 1.0);
    return output;
}

[shader("fragment")]
float4 groundFrag(GroundOutput input) : SV_Target
{
    // Find the direction this pixel looks in; z < 0 means below the horizon.
    float4 point = mul(camera.horizontalFromClip, float4(input.ndc, 0.5, 1.0));
    float height = normalize(point.xyz / point.w).z;

    float pixel = fwidth(height);
    float coverage = smoothstep(-pixel, pixel, -height); // anti-aliased edge

    // Earth that darkens toward your feet, with a lit rim along the horizon.
    float depth = saturate(-height * 2.5);
    float3 soil = lerp(float3(0.060, 0.042, 0.024), float3(0.016, 0.011, 0.007), depth);
    float rim = 1.0 - smoothstep(0.0, 4.0 * pixel, -height);
    float3 color = lerp(soil, float3(0.30, 0.22, 0.13), rim);

    return float4(color, coverage);
}

// ---- Overlay helpers -------------------------------------------------------

// Two triangles forming a square.
static const float2 quadCorners[6] = {
    float2(-1, -1), float2(1, -1), float2(1, 1),
    float2(-1, -1), float2(1, 1), float2(-1, 1),
};

// ---- Compass ---------------------------------------------------------------

struct CompassOutput
{
    float4 position : SV_Position;
    float2 local; // -1..1 across the dial, y pointing down
};

[shader("vertex")]
CompassOutput compassVert(uint index : SV_VulkanVertexID)
{
    CompassOutput output;
    output.local = quadCorners[index];
    float2 pixel = camera.compass.xy + output.local * camera.compass.z;
    output.position = float4(pixel / camera.screen.xy * 2.0 - 1.0, 0.0, 1.0);
    return output;
}

// Distance from p to the line segment a-b.
float segment(float2 p, float2 a, float2 b)
{
    float2 pa = p - a;
    float2 ba = b - a;
    return length(pa - ba * saturate(dot(pa, ba) / dot(ba, ba)));
}

// The letters are built from strokes in a box from (-1,-1) to (1,1).
float letterDistance(int letter, float2 p, float2 size)
{
#define STROKE(ax, ay, bx, by) d = min(d, segment(p, float2(ax, ay) * size, float2(bx, by) * size))
    float d = 1000.0;
    switch (letter)
    {
    case 0: // N
        STROKE(-1, 1, -1, -1);
        STROKE(-1, -1, 1, 1);
        STROKE(1, 1, 1, -1);
        break;
    case 1: // E
        STROKE(-1, -1, -1, 1);
        STROKE(-1, -1, 1, -1);
        STROKE(-1, 0, 0.6, 0);
        STROKE(-1, 1, 1, 1);
        break;
    case 2: // S
        STROKE(1, -1, -1, -1);
        STROKE(-1, -1, -1, 0);
        STROKE(-1, 0, 1, 0);
        STROKE(1, 0, 1, 1);
        STROKE(1, 1, -1, 1);
        break;
    default: // W
        STROKE(-1.3, -1, -0.65, 1);
        STROKE(-0.65, 1, 0, -0.3);
        STROKE(0, -0.3, 0.65, 1);
        STROKE(0.65, 1, 1.3, -1);
        break;
    }
#undef STROKE
    return d;
}

// Paints a color over what is already there, using a distance for smooth edges.
void paint(inout float4 result, float3 color, float distance, float pixel)
{
    float coverage = 1.0 - smoothstep(-pixel, pixel, distance);
    result.rgb = lerp(result.rgb, color, coverage);
    result.a = max(result.a, coverage);
}

[shader("fragment")]
float4 compassFrag(CompassOutput input) : SV_Target
{
    float2 p = input.local;
    float pixel = 1.0 / camera.compass.z;
    float radius = length(p);

    // Dial: translucent disc with an outline.
    float4 result = float4(0.02, 0.03, 0.07, 0.75 * (1.0 - smoothstep(0.96 - pixel, 0.96 + pixel, radius)));
    paint(result, float3(0.25, 0.30, 0.42), abs(radius - 0.96) - 0.02, pixel);

    // Fixed marker at the top: this is the way you are facing.
    float marker = max(abs(p.x) - 0.5 * (-0.76 - p.y), max(p.y + 0.76, -0.96 - p.y));
    paint(result, float3(0.9, 0.9, 0.9), marker, pixel);

    // The letters stay upright and move around the dial as you turn.
    for (int letter = 0; letter < 4; ++letter)
    {
        float angle = float(letter) * 1.5707963 - camera.compass.w;
        float2 center = float2(sin(angle), -cos(angle)) * 0.56;
        float3 color = letter == 0 ? float3(1.0, 0.12, 0.08) : float3(0.75, 0.78, 0.85);
        float distance = letterDistance(letter, p - center, float2(0.09, 0.13)) - 0.028;
        paint(result, color, distance, pixel);
    }

    return result;
}

// ---- Selected star ---------------------------------------------------------

struct HighlightOutput
{
    float4 position : SV_Position;
    float2 offset; // pixels from the star
};

[shader("vertex")]
HighlightOutput highlightVert(uint index : SV_VulkanVertexID)
{
    // Room for the ring and its ticks. Collapses to nothing if no star is picked.
    float halfSize = camera.highlight.z * 2.0;

    HighlightOutput output;
    output.offset = quadCorners[index] * halfSize;
    float2 pixel = camera.highlight.xy + output.offset;
    output.position = float4(pixel / camera.screen.xy * 2.0 - 1.0, 0.0, 1.0);
    return output;
}

[shader("fragment")]
float4 highlightFrag(HighlightOutput input) : SV_Target
{
    float2 p = input.offset;
    float distance = length(p);
    float radius = camera.highlight.z + 2.0 * sin(camera.screen.z * 5.0); // pulses
    float3 gold = float3(1.0, 0.65, 0.1);

    // Soft glow and bright core over the star itself.
    float glow = exp(-distance * distance / 40.0);
    float4 result = float4(float3(1.0, 0.85, 0.5), 0.8 * glow);

    // Ring with four ticks pointing inward at the star.
    paint(result, gold, abs(distance - radius) - 1.2, 1.0);
    float2 q = abs(p);
    float tick = segment(float2(max(q.x, q.y), min(q.x, q.y)),
                         float2(radius + 4.0, 0.0), float2(radius + 12.0, 0.0));
    paint(result, gold, tick - 1.2, 1.0);

    return result;
}
