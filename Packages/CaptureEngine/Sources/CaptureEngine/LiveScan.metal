#include <metal_stdlib>
using namespace metal;

// MARK: - Pass 0: Fullscreen YCbCr Camera Feed

struct CameraVertexOut {
    float4 position [[position]];
    float2 texCoord;
};

struct CameraUniforms {
    float3x3 displayTransform; // Maps normalized screen UV [0,1] -> camera image UV [0,1]
};

vertex CameraVertexOut live_camera_vertex(
    uint vid [[vertex_id]],
    constant CameraUniforms& u [[buffer(0)]]
) {
    // Fullscreen triangle covering NDC [-1, 1]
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

// MARK: - Pass 1 & Pass 3: Unified 3D Progress Mesh (Depth/Stencil + Barycentric AA Wireframe)

struct MeshVertexIn {
    float3 position   [[attribute(0)]];
    float3 bary       [[attribute(1)]];
    float  confidence [[attribute(2)]];
};

struct MeshUniforms {
    float4x4 viewProjection;
};

struct MeshVertexOut {
    float4 position [[position]];
    float3 bary;
    float  confidence;
};

vertex MeshVertexOut live_mesh_vertex(
    const device MeshVertexIn* verts [[buffer(0)]],
    constant MeshUniforms& u [[buffer(1)]],
    uint vid [[vertex_id]]
) {
    MeshVertexIn v = verts[vid];
    MeshVertexOut out;
    out.position = u.viewProjection * float4(v.position, 1.0);
    out.bary = v.bary;
    out.confidence = v.confidence;
    return out;
}

fragment float4 live_mesh_depth_only_fragment(MeshVertexOut in [[stage_in]]) {
    return float4(0.0);
}

/// Smooth anti-aliased 1px wireframe via barycentric screen-space derivatives (`fwidth`),
/// fading smoothly from soft cyan-white (fresh) to crisp pure white (converged).
fragment float4 live_mesh_bary_wireframe_fragment(MeshVertexOut in [[stage_in]]) {
    float3 d = fwidth(in.bary);
    float3 a3 = smoothstep(float3(0.0), d * 1.15, in.bary);
    float edgeFactor = 1.0 - min(min(a3.x, a3.y), a3.z);
    if (edgeFactor < 0.03) discard_fragment();

    float t = clamp((in.confidence - 0.5) / 4.0, 0.0, 1.0);
    float3 freshColor = float3(0.68, 0.88, 1.0);
    float3 fittedColor = float3(1.0, 1.0, 1.0);
    float3 col = mix(freshColor, fittedColor, t);
    float alpha = mix(0.45, 0.78, t) * edgeFactor;
    return float4(col, alpha);
}

// MARK: - Pass 2: Fullscreen Unscanned Translucent Blue Veil (drawn where Stencil == 0)

vertex float4 live_veil_vertex(uint vid [[vertex_id]]) {
    const float2 pos[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    return float4(pos[vid], 0.0, 1.0);
}

fragment float4 live_veil_fragment() {
    return float4(0.16, 0.32, 0.78, 0.38);
}

// MARK: - Pass 4: Camera Frustum Trajectory Lines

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
