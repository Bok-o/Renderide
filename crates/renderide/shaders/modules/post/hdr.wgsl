//! Finite scene color for HDR post-processing.

#define_import_path renderide::post::hdr

const F16_MAX: f32 = 65504.0;
const F32_INFINITY_BITS: u32 = 0x7f800000u;

fn finite_or_zero(value: f32) -> f32 {
    // An all-ones exponent identifies both infinities and NaNs without float comparisons.
    let exponent = bitcast<u32>(value) & F32_INFINITY_BITS;
    return select(value, 0.0, exponent == F32_INFINITY_BITS);
}

fn finite_rgb(color: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(finite_or_zero(color.r), finite_or_zero(color.g), finite_or_zero(color.b));
}

fn scene_color(rgb: vec3<f32>, alpha: f32) -> vec4<f32> {
    // Negative lights require signed scene color. Only the bloom source is nonnegative.
    let color = vec4<f32>(finite_rgb(rgb), finite_or_zero(alpha));
    return clamp(color, vec4<f32>(-F16_MAX), vec4<f32>(F16_MAX));
}
