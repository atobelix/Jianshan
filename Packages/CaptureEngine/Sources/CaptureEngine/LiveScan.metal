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

struct MeshUniforms {
    float4x4 viewProjection;
};

struct MeshVertex {
    float3 position;
};

vertex float4 live_mesh_vertex(
    const device MeshVertex* verts [[buffer(0)]],
    constant MeshUniforms& u [[buffer(1)]],
    uint vid [[vertex_id]]
) {
    return u.viewProjection * float4(verts[vid].position, 1.0);
}

// Subtle translucent teal tint on covered triangles so user sees covered vs uncovered areas clearly
fragment float4 live_mesh_fill_fragment() {
    return float4(0.18, 0.86, 0.82, 0.14);
}

// Crisp theme-teal wireframe edges of the adaptive subdividing triangle mesh
fragment float4 live_mesh_wireframe_fragment() {
    return float4(0.28, 0.94, 0.88, 0.85);
}

// MARK: - Pass 2: Camera Frustum Trajectory Lines

fragment float4 live_frustum_fragment() {
    return float4(0.95, 0.98, 1.0, 0.45);
}
