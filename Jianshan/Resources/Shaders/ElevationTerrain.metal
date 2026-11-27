#include <metal_stdlib>
#include <RealityKit/RealityKit.h>

using namespace metal;

// Classic cartographic hypsometric tint ramp: Blue -> Green -> Yellow -> Brown -> White
static half3 hypsometricColor(float t) {
    float x = clamp(t, 0.0f, 1.0f);
    const half3 c0 = half3(0.11h, 0.36h, 0.65h); // Deep valley blue
    const half3 c1 = half3(0.24h, 0.62h, 0.42h); // Foothill green
    const half3 c2 = half3(0.86h, 0.80h, 0.38h); // Mid-slope ochre yellow
    const half3 c3 = half3(0.62h, 0.38h, 0.22h); // Ridge brown
    const half3 c4 = half3(0.95h, 0.96h, 0.97h); // Peak snow white

    if (x < 0.25f) {
        return mix(c0, c1, half(x / 0.25f));
    } else if (x < 0.50f) {
        return mix(c1, c2, half((x - 0.25f) / 0.25f));
    } else if (x < 0.78f) {
        return mix(c2, c3, half((x - 0.50f) / 0.28f));
    } else {
        return mix(c3, c4, half((x - 0.78f) / 0.22f));
    }
}

/// RealityKit CustomMaterial surface shader:
/// Uses `model_position().y` (NOT `world_position().y`) so elevation colors and procedural
/// contours stay strictly locked to the terrain mesh surface as the user rotates/tilts the model.
/// custom_parameter() layout:
///   x = minElevation (model-space meters)
///   y = maxElevation (model-space meters)
///   z = contourInterval (meters, e.g. 0.1 / 0.5 / 1.0)
///   w = flags (> 0.5 enables procedural contours)
[[visible]]
void elevation_terrain_surface(realitykit::surface_parameters params) {
    float4 uniform = params.uniforms().custom_parameter();
    float minElev = uniform.x;
    float maxElev = max(uniform.y, minElev + 0.05f);
    float contourInterval = max(uniform.z, 0.05f);
    bool showContours = uniform.w > 0.5f;

    // Model-space local elevation so tint & contours move rigidly with the terrain
    float localElev = params.geometry().model_position().y;
    float normalizedElev = (localElev - minElev) / (maxElev - minElev);
    half3 baseColor = hypsometricColor(normalizedElev);

    if (showContours) {
        float scaledMinor = localElev / contourInterval;
        float distMinor = abs(fract(scaledMinor - 0.5f) - 0.5f) / max(fwidth(scaledMinor), 1e-4f);
        float minorMask = 1.0f - smoothstep(0.65f, 1.45f, distMinor);

        float scaledMajor = localElev / (contourInterval * 5.0f);
        float distMajor = abs(fract(scaledMajor - 0.5f) - 0.5f) / max(fwidth(scaledMajor), 1e-4f);
        float majorMask = 1.0f - smoothstep(1.1f, 2.2f, distMajor);

        half3 contourInk = half3(0.08h, 0.09h, 0.11h);
        baseColor = mix(baseColor, contourInk, half(minorMask * 0.42f));
        baseColor = mix(baseColor, contourInk, half(majorMask * 0.82f));
    }

    params.surface().set_base_color(baseColor);
    params.surface().set_roughness(0.78h);
    params.surface().set_metallic(0.02h);
}
