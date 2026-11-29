#include <metal_stdlib>
using namespace metal;

// MARK: - Pass 0: Fullscreen YCbCr Camera Feed

struct CameraVertexOut {
    float4 position [[position]];
    float2 texCoord;
};

struct CameraUniforms {
    float3x3 displayTransform;
};

vertex CameraVertexOut live_camera_vertex(
    uint vid [[vertex_id]],
    constant CameraUniforms& u [[buffer(0)]]
) {
    const float2 pos[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    const float2 uv[3] = {
        float2(0.0, 1.0),
        float2(2.0, 1.0),
        float2(0.0, -1.0)
    };
    CameraVertexOut out;
    out.position = float4(pos[vid], 1.0, 1.0);
    float3 mapped = u.displayTransform * float3(uv[vid], 1.0);
    out.texCoord = mapped.xy;
    return out;
}

fragment float4 live_camera_fragment(
    CameraVertexOut in [[stage_in]],
    texture2d<float, access::sample> yTex [[texture(0)]],
    texture2d<float, access::sample> cbcrTex [[texture(1)]]
) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float yRaw = yTex.sample(s, in.texCoord).r;
    float2 cbcrRaw = cbcrTex.sample(s, in.texCoord).rg;

    // ARKit BT.601 video-range (Y: 16..235, CbCr: 16..240) -> RGB
    float y = (yRaw - (16.0 / 255.0)) * (255.0 / 219.0);
    float2 cbcr = (cbcrRaw - float2(0.5, 0.5)) * (255.0 / 224.0);
    float r = y + 1.402 * cbcr.y;
    float g = y - 0.344136 * cbcr.x - 0.714136 * cbcr.y;
    float b = y + 1.772 * cbcr.x;
    return float4(clamp(float3(r, g, b), 0.0, 1.0), 1.0);
}

// MARK: - Pass 1: Instanced 7-Level Multi-Resolution Gaussian Surfels (Streaming MVS)

struct GPUSurfel {
    float3 position;
    float  sigma;
    float3 normal;
    uint   rgba8;
};

struct SurfelUniforms {
    float4x4 viewProjection;
    float4   cameraPosition;
    float    extentSigmas;
    float    minFacingCosine;
};

struct SurfelVertexOut {
    float4 position [[position]];
    float2 localSigma;
    float4 color;
};

vertex SurfelVertexOut live_surfel_vertex(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    const device GPUSurfel* surfels [[buffer(0)]],
    constant SurfelUniforms& u [[buffer(1)]]
) {
    const float2 corners[4] = {
        float2(-1.0, -1.0),
        float2( 1.0, -1.0),
        float2(-1.0,  1.0),
        float2( 1.0,  1.0)
    };
    GPUSurfel s = surfels[iid];
    float3 viewDir = normalize(u.cameraPosition.xyz - s.position);
    float3 n = length(s.normal) > 1e-4 ? normalize(s.normal) : viewDir;
    if (dot(n, viewDir) < 0.0) n = -n;

    // Tilt grazing surfels slightly toward camera so thin surfaces stay legible
    float facing = dot(n, viewDir);
    if (facing < u.minFacingCosine) {
        n = normalize(mix(n, viewDir, (u.minFacingCosine - facing) / max(1.0 - facing, 1e-3)));
    }

    float3 upRef = abs(n.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = normalize(cross(upRef, n));
    float3 bitangent = cross(n, tangent);

    float2 c = corners[vid] * u.extentSigmas;
    float3 worldPos = s.position + (tangent * c.x + bitangent * c.y) * s.sigma;

    SurfelVertexOut out;
    out.position = u.viewProjection * float4(worldPos, 1.0);
    out.localSigma = c;
    float r = float(s.rgba8 & 0xFFu) / 255.0;
    float g = float((s.rgba8 >> 8) & 0xFFu) / 255.0;
    float b = float((s.rgba8 >> 16) & 0xFFu) / 255.0;
    float a = float((s.rgba8 >> 24) & 0xFFu) / 255.0;
    out.color = float4(r, g, b, a);
    return out;
}

fragment float4 live_surfel_fragment(SurfelVertexOut in [[stage_in]]) {
    float r2 = dot(in.localSigma, in.localSigma);
    if (r2 > 1.0) discard_fragment();
    float edge = smoothstep(1.0, 0.45, r2);
    float alpha = in.color.a * edge;
    if (alpha < 0.05) discard_fragment();
    // Crisp theme-teal micro-dots blended slightly with real surface hue
    float3 themeTeal = float3(0.28, 0.92, 0.86);
    float3 col = mix(themeTeal, in.color.rgb, 0.25);
    return float4(col, alpha);
}

// MARK: - Pass 1b: Crisp 3D Triangle Wireframe Mesh

struct WireframeUniforms {
    float4x4 viewProjection;
};

struct WireframeVertex {
    float3 position;
};

vertex float4 live_wireframe_vertex(
    const device WireframeVertex* verts [[buffer(0)]],
    constant WireframeUniforms& u [[buffer(1)]],
    uint vid [[vertex_id]]
) {
    return u.viewProjection * float4(verts[vid].position, 1.0);
}

fragment float4 live_wireframe_fragment() {
    return float4(0.28, 0.92, 0.86, 0.78);
}

// MARK: - Pass 2: Camera Frustum Trajectory Lines

struct MeshUniforms {
    float4x4 viewProjection;
};

struct FrustumVertex {
    float3 position;
};

vertex float4 live_frustum_vertex(
    const device FrustumVertex* verts [[buffer(0)]],
    constant MeshUniforms& u [[buffer(1)]],
    uint vid [[vertex_id]]
) {
    return u.viewProjection * float4(verts[vid].position, 1.0);
}

fragment float4 live_frustum_fragment() {
    return float4(0.30, 0.92, 0.85, 0.55);
}
