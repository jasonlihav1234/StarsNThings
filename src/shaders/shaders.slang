// Stars (one point sprite each), the ground below the horizon, a ring around
// the selected star, and a compass.
// Shader file that is written in Slang, code that runs on GPU rather than CPU (C++ program supplies star data and camera, this turns them into pixels)
// vertex shader = run once per vertex, tells you where on the screen it goes
// fragment shader = rasterizer determines what fragments inside a shape, fragment shader states what colour it iseaddcvxa  Z0UIUJHHLKYUUNUJNN,

// defines info shader needs to render scene
// c++ app fills this struct and sends it to the GPU
struct Camera
{
    float4x4 horizontalFromEquatorial; // changes with time and location
    float4x4 clipFromHorizontal;       // changes with where you look
    float4x4 horizontalFromClip;       // inverse of the above
    float4 compass;                    // center x, center y, radius (pixels), heading (radians)
    float4 screen;                     // width and height in pixels; z = time in seconds
    float4 highlight;                  // center x, center y, ring radius (0 = no star)
};

// shader runs on GPU, cannot see C++ variables, need to agree on meeting point
// descriptor = tells GPU where reesource is and what type it is (here it would be uniform buffer at this place in memory), binding = number of the socket descriptor is plugged into
// [[vk::binding(0, 0)]] = extra info to compiler, (binding, set)
// ConstantBuffer = block data that is read-only and stays for whole draw, called Uniform Buffer, Camera = how to interpret bytes
// usually new descriptor set for things that update differently, if you have camera and textures on same descriptor set, when texture changes you have to copy over camera as well (vulkan attaches whole set a time)
[[vk::binding(0, 0)]]
ConstantBuffer<Camera> camera;

// Per-vertex data; must match StarVertex in sky.hpp.
// [[vk::location(0)]] = fill this field from vertex input slot number 0, c++ code should match
struct VertexInput
{
    [[vk::location(0)]] float3 direction;
    [[vk::location(1)]] float magnitude;
    [[vk::location(2)]] float3 color;
};

// SV_Position = where vertex is on screen in clip space, GPU uses it draw, used by rasterizer
// SV_PointSIze = how wide a star square is in pixels, used for points, not used triangles
struct VertexOutput
{
    float4 position : SV_Position;
    float pointSize : SV_PointSize;
    float3 color;
};

[shader("vertex")] // vertex shader entry point
VertexOutput vertMain(VertexInput input)
{
    VertexOutput output;

    // matrix multiply to convert equatorial to horizontal, get the xyz values
    float3 local = mul(camera.horizontalFromEquatorial, float4(input.direction, 1.0)).xyz;
    // matrix multiply to convert horizontal to clip
    output.position = mul(camera.clipFromHorizontal, float4(local, 1.0));

    // z is height relative to horizon, < 0.0 = below horizon
    if (local.z < 0.0)
    {
        // vulkan conventional clip-space depth range is 0 <= z <= w, here w = 1 and z = 2 so outside of visible region, clip it
        output.position = float4(0.0, 0.0, 2.0, 1.0);
    }

    // Brighter stars (lower magnitude) are drawn larger and more intense.
    // clamp(value, minimum, maximum)
    // lower magnituder = bright star
    output.pointSize = clamp(8.0 - input.magnitude, 2.5, 9.0);

    // input.magnitude - 1.0 = how much fainter than magnitude 1
    // (input.magnitude - 1.0) * 0.16 = lose 16% for each magnitude step
    // 1.0 - (input.magnitude - 1.0) * 0.16 = percentage brightness
    output.color = input.color * clamp(1.0 - (input.magnitude - 1.0) * 0.16, 0.12, 1.0);
    return output; // hand to rasterizer
}

// making the square a circle
// SV_PointCoord -> coorindate of pixel [(0.0, 0.0) or (0.5, 0.5) or (1.0, 1.0) etc] 
[shader("fragment")]
float4 fragMain(float3 color, float2 pointCoord : SV_PointCoord) : SV_Target
{
    // Turn the square point into a soft round dot.
    // larger distance = less bright
    // length(pointCoord - 0.5) -> distance from center
    // 0 up to 0.2, smooth increase from 0.2 to 0.5, 1 larger than 0.5
    float falloff = 1.0 - smoothstep(0.2, 0.5, length(pointCoord - 0.5));
    return float4(color * falloff, 1.0); // returns final RGBA colour, alpha set to 1.0
}

// ---- Ground ----------------------------------------------------------------
// Ground uses full-screen procedural rendering, shader calculates what each pixel should be based on directoin pixel represents

// SV = GPU reads it
// ndc = normalized device coordinates, between -1 and +1
struct GroundOutput
{
    float4 position : SV_Position; // used by GPU
    float2 ndc; // used by fragment shader
};

// SV_VulkanVertexID = the number of the vertex being processed, GPU generates it, we request via C++
[shader("vertex")]
GroundOutput groundVert(uint index : SV_VulkanVertexID)
{
    // A single oversized triangle that covers the whole screen.
    GroundOutput output;

    // make three corners without storign them, << 1 = double number, & 2 = keeps on twos bit so only 0 or 2
    // generate three corners for a triangle
    // * 2.0 - 1.0 -> converts it to ndc
    output.ndc = float2((index << 1) & 2, index & 2) * 2.0 - 1.0;
    output.position = float4(output.ndc, 0.0, 1.0); // store position in clip space
    return output;
}

// SV_Target = labels function return value as colour to write to the image being drawn -> SV_Position is vertex shader output to GPU, SV_Target is fragment shader's
// runs for fragments covered by the triangle
[shader("fragment")]
float4 groundFrag(GroundOutput input) : SV_Target
{
    // Find the direction this pixel looks in; z < 0 means below the horizon.
    // Reverse what we did when rendering stars, 0.5 = chosen clip-space depth value
    float4 point = mul(camera.horizontalFromClip, float4(input.ndc, 0.5, 1.0));
    float height = normalize(point.xyz / point.w).z; // normalise converts resulting vector into unit direction vector

    float pixel = fwidth(height); // GPU derivative function, how much height changes from this pixel to the next one
    float coverage = smoothstep(-pixel, pixel, -height); // anti-aliased edge, -height = how far below horizon, smooth transition at horizon

    // Earth that darkens toward your feet, with a lit rim along the horizon.
    // 2.5 controls how quickly soil gets darker, 0 is lighter brown and 1 is darkest, multiplying by 2.5 makes it go darker sooner
    float depth = saturate(-height * 1.3); // saturate = clamp(x, 0, 1), 2.5 = full darkness at height = -0.4
    float3 soil = lerp(float3(0.060, 0.042, 0.024), float3(0.016, 0.011, 0.007), depth); // lerp(a, b, t) -> t = 0 gives a, t = 1 gives b, t = 0.5 gives half of each
    float rim = 1.0 - smoothstep(0.0, 4.0 * pixel, -height); // rim is 1 at horizon
    float3 color = lerp(soil, float3(0.30, 0.22, 0.13), rim);

    return float4(color, coverage);
}

// ---- Overlay helpers -------------------------------------------------------

// Two triangles forming a square. -> Compass and star overlay uses this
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
    // camera.compass.xy = compass centre
    // camera.compass.z = compass radius
    // 
    float2 pixel = camera.compass.xy + output.local * camera.compass.z;
    output.position = float4(pixel / camera.screen.xy * 2.0 - 1.0, 0.0, 1.0); // GPU needs clip coordiantes not pixels
    return output;
}

// Distance from p to the line segment a-b.
// positive dot product = generally same direction, 0 = at a right angle to each other, negative = opposite ways. size is how far
float segment(float2 p, float2 a, float2 b)
{
    float2 pa = p - a;
    float2 ba = b - a;
    // dot(ba, ba) is the points you get if you travel fully along the line
    // dot(pa, ba) is the points you get if you travel to where pa ends on the line
    // ba * t would be the arrow from a to the shadow
    // subtracting vectors gives displacement vector between them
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
    // negtaive distance = inside shape, zero = at boundary, positive = outside the shape
    // distance is the number checked in range -pixel <= distance <= pixel
    float coverage = 1.0 - smoothstep(-pixel, pixel, distance);
    result.rgb = lerp(result.rgb, color, coverage);
    result.a = max(result.a, coverage); // updates the alpha value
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
        // 1.5707963 is 90 degrees in radians, subtracting by heading slides them around the dial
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
    float2 p = input.offset; // vector from star to this pixel
    float distance = length(p);

    // camera.scren.z is time, sin goes from -1 to 1, 2.0 * ... = go from 2 pixels bigger to 2 pixels smaller over and over
    float radius = camera.highlight.z + 2.0 * sin(camera.screen.z * 5.0); // pulses
    float3 gold = float3(1.0, 0.65, 0.1);

    // Soft glow and bright core over the star itself.
    float glow = exp(-distance * distance / 40.0); // -d^2 / 40.0 -> further away from pixel then less glow
    // red, green, blue, alpha
    float4 result = float4(float3(1.0, 0.85, 0.5), 0.8 * glow);

    // Ring with four ticks pointing inward at the star.
    paint(result, gold, abs(distance - radius) - 1.2, 1.0);
    float2 q = abs(p);
    
    // finds the length of each point to the line, if it is not within tick - 1.2 then do not colour
    float tick = segment(float2(max(q.x, q.y), min(q.x, q.y)),
                         float2(radius + 4.0, 0.0), float2(radius + 12.0, 0.0));
    // if the pixel is close enough to the line then tick - 1.2 will be negative
    paint(result, gold, tick - 1.2, 1.0);

    return result;
}
