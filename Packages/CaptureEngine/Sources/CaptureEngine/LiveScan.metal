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

// MARK: - Pass 1a & 1b: Single Continuous Adaptive Subdividing Triangle Mesh
// Vertex layout: float4(x, y, z, coverage) where coverage in [0, 1]:
//   0.0 = coarse / needs rescan (warm translucent amber tint)
//   1.0 = tightly fitted & subdivided (crisp theme-teal translucent surface)

struct MeshUniforms {
    float4x4 viewProjection;
};

struct MeshVertexOut {
    float4 position [[position]];
    float coverage;
};

vertex MeshVertexOut live_mesh_vertex(
    const device float4* verts [[buffer(0)]],
    constant MeshUniforms& u [[buffer(1)]],
    uint vid [[vertex_id]]
) {
    float4 v = verts[vid];
    MeshVertexOut out;
    out.position = u.viewProjection * float4(v.xyz, 1.0);
    out.coverage = clamp(v.w, 0.0, 1.0);
    return out;
}

// Translucent triangle surface guiding user coverage:
// Uncovered coarse areas glow softly warm so user immediately sees where to rescan;
// Fitted refined areas turn calm translucent theme-teal hugging the real 3D object.
fragment float4 live_mesh_fill_fragment(MeshVertexOut in [[stage_in]]) {
    float c = smoothstep(0.05, 0.85, in.coverage);
    float4 uncoveredColor = float4(1.00, 0.72, 0.30, 0.16);
    float4 fittedColor    = float4(0.16, 0.86, 0.82, 0.12);
    return mix(uncoveredColor, fittedColor, c);
}

// Crisp triangle wireframe edges transitioning from muted warm-amber to bright theme-teal
fragment float4 live_mesh_wireframe_fragment(MeshVertexOut in [[stage_in]]) {
    float c = smoothstep(0.05, 0.85, in.coverage);
    float4 uncoveredEdge = float4(1.00, 0.78, 0.42, 0.50);
    float4 fittedEdge    = float4(0.28, 0.96, 0.90, 0.88);
    return mix(uncoveredEdge, fittedEdge, c);
}

// MARK: - Pass 2: Camera Frustum Trajectory Lines

fragment float4 live_frustum_fragment(MeshVertexOut in [[stage_in]]) {
    return float4(0.95, 0.98, 1.0, 0.38);
}
