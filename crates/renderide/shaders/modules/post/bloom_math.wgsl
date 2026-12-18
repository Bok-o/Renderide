//! Pure bloom threshold, firefly reduction, and composite math.

#define_import_path renderide::post::bloom_math

#import renderide::post::hdr as hdr

/// Rec. 709 luminance in linear space.
fn rec709_luminance(v: vec3<f32>) -> f32 {
    return dot(v, vec3<f32>(0.2126, 0.7152, 0.0722));
}

/// Karis firefly reduction weight, applied per 13-tap downsample group.
fn karis_average(color: vec3<f32>) -> f32 {
    let luma = rec709_luminance(color) / 4.0;
    return 1.0 / (1.0 + luma);
}

/// Unity-style quadratic soft-knee threshold.
fn soft_threshold(color: vec3<f32>, threshold_precomputations: vec4<f32>) -> vec3<f32> {
    let brightness = max(color.r, max(color.g, color.b));
    var softness = brightness - threshold_precomputations.y;
    softness = clamp(softness, 0.0, threshold_precomputations.z);
    softness = softness * softness * threshold_precomputations.w;
    var contribution = max(brightness - threshold_precomputations.x, softness);
    contribution /= max(brightness, 1e-5);
    return color * contribution;
}

fn positive_bloom_source(color: vec3<f32>) -> vec3<f32> {
    // Reject bad taps before Karis can multiply infinity by zero. Negative values have the
    // sign bit set, so one unsigned comparison also excludes them and all NaN encodings.
    let valid = bitcast<vec3<u32>>(color) < vec3<u32>(hdr::F32_INFINITY_BITS);
    return min(select(vec3<f32>(0.0), color, valid), vec3<f32>(hdr::F16_MAX));
}

fn bloom_source(color: vec3<f32>, threshold_precomputations: vec4<f32>) -> vec3<f32> {
    var source = positive_bloom_source(color);
    if (threshold_precomputations.x > 0.0) {
        source = soft_threshold(source, threshold_precomputations);
    }
    return source;
}

fn composite(
    scene_rgb: vec3<f32>,
    bloom_rgb: vec3<f32>,
    threshold_precomputations: vec4<f32>,
    intensity: f32,
    energy_conserving: f32,
) -> vec3<f32> {
    let scene = hdr::finite_rgb(scene_rgb);
    let bloom = positive_bloom_source(bloom_rgb);
    let strength = hdr::finite_or_zero(intensity);
    let t = clamp(strength, 0.0, 1.0);
    let energy = scene + t * (bloom - bloom_source(scene, threshold_precomputations));
    let additive = scene + strength * bloom;
    return mix(additive, energy, energy_conserving);
}
