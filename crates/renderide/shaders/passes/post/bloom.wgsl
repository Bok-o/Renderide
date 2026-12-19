//! Physically-based dual-filter bloom.
//!
//! Provides four `@fragment` entry points sharing the same vertex shader:
//!
//! * `fs_downsample_first` -- first downsample of the HDR scene color with Karis firefly
//!   reduction and optional soft-knee threshold. Writes bloom mip 0.
//! * `fs_downsample` -- 13-tap downsample between bloom mips N and N+1.
//! * `fs_upsample` -- 3x3 tent upsample; pipelines using this entry point enable
//!   constant-factor blending so the output accumulates into the mip above.
//! * `fs_composite` -- final combine pass reading the scene HDR (group 0) and bloom mip 0
//!   (group 1) and writing the chain output; performs the composite math in-shader so the
//!   pipeline can use the default `Replace` blend state.
//!
//! Build script emits `bloom_default` and `bloom_multiview` targets -- the multiview variant
//! substitutes `@builtin(view_index)` for array sampling so the left/right stereo layers are
//! scattered independently.

#import renderide::core::fullscreen as fs
#import renderide::post::bloom_math as bm
#import renderide::post::hdr as hdr

/// Per-frame bloom parameters shared across all four entry points.
struct BloomUniforms {
    /// `[threshold, threshold - knee, 2 * knee, 0.25 / (knee + 1e-4)]`, precomputed on CPU
    /// (Unity-style quadratic soft-knee curve). `threshold <= 0` disables the prefilter.
    threshold_precomputations: vec4<f32>,
    /// Composite intensity (linear scatter factor). `0.0` disables bloom (chain gates before
    /// the pass).
    intensity: f32,
    /// `1.0` -> source-redistributing composite; `0.0` -> additive composite.
    energy_conserving: f32,
    /// Padding to 16-byte alignment (std140-compatible).
    _pad: vec2<f32>,
}

@group(0) @binding(0) var src_texture: texture_2d_array<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var<uniform> uniforms: BloomUniforms;

/// Composite-only: bloom mip 0 sampled during the final combine.
@group(1) @binding(0) var bloom_texture: texture_2d_array<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> fs::FullscreenVertexOutput {
    return fs::vertex_main(vid);
}

/// Holds the 5 weighted sample groups the 13-tap kernel produces. `fs_downsample_first` applies
/// Karis per-group before summing; `fs_downsample` sums directly.
struct Tap13Groups {
    g0: vec3<f32>,
    g1: vec3<f32>,
    g2: vec3<f32>,
    g3: vec3<f32>,
    g4: vec3<f32>,
}

// Within each group the taps are two texels apart, so a single interior source pixel
// cannot contribute to two taps even with bilinear sampling. Limit an unsupported peak
// before it can saturate multiple Karis groups. Leave four exposed units of headroom
// (one isolated tap contributes at most 0.5 on black, the default knee onset).
fn group_sum(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>, first: bool) -> vec3<f32> {
    if (!first) {
        return a + b + c + d;
    }
    let peak = max(max(vec4<f32>(a.r, b.r, c.r, d.r), vec4<f32>(a.g, b.g, c.g, d.g)),
                   vec4<f32>(a.b, b.b, c.b, d.b));
    let pair = max(peak, peak.yxwz);
    let neighbors = max(peak.yxwz, pair.zwxy);
    // Scale RGB together to preserve hue. Two comparable taps support each other.
    let scale = min(vec4<f32>(1.0), (2.0 * neighbors + 4.0) / max(peak, vec4<f32>(4.0)));
    return a * scale.x + b * scale.y + c * scale.z + d * scale.w;
}

fn sample_13_groups(uv: vec2<f32>, view: u32, first: bool) -> Tap13Groups {
    let a = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>(-2,  2)).rgb);
    let b = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>( 0,  2)).rgb);
    let c = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>( 2,  2)).rgb);
    let d = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>(-2,  0)).rgb);
    let e = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view).rgb);
    let f = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>( 2,  0)).rgb);
    let g = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>(-2, -2)).rgb);
    let h = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>( 0, -2)).rgb);
    let i = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>( 2, -2)).rgb);
    let j = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>(-1,  1)).rgb);
    let k = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>( 1,  1)).rgb);
    let l = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>(-1, -1)).rgb);
    let m = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>( 1, -1)).rgb);
    var out: Tap13Groups;
    out.g0 = group_sum(a, b, d, e, first) * (0.125 / 4.0);
    out.g1 = group_sum(b, c, e, f, first) * (0.125 / 4.0);
    out.g2 = group_sum(d, e, g, h, first) * (0.125 / 4.0);
    out.g3 = group_sum(e, f, h, i, first) * (0.125 / 4.0);
    out.g4 = group_sum(j, k, l, m, first) * (0.5   / 4.0);
    return out;
}

fn sample_plain_13_tap(uv: vec2<f32>, view: u32) -> vec3<f32> {
    let groups = sample_13_groups(uv, view, false);
    return groups.g0 + groups.g1 + groups.g2 + groups.g3 + groups.g4;
}

fn sample_tent_3x3(uv: vec2<f32>, view: u32) -> vec3<f32> {
    let a = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>(-1,  1)).rgb);
    let b = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>( 0,  1)).rgb);
    let c = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>( 1,  1)).rgb);
    let d = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>(-1,  0)).rgb);
    let e = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view).rgb);
    let f = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>( 1,  0)).rgb);
    let g = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>(-1, -1)).rgb);
    let h = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>( 0, -1)).rgb);
    let i = bm::positive_bloom_source(textureSample(src_texture, src_sampler, uv, view, vec2<i32>( 1, -1)).rgb);
    var sample = e * 0.25;
    sample += (b + d + f + h) * 0.125;
    sample += (a + c + g + i) * 0.0625;
    return sample;
}

#ifdef MULTIVIEW
@fragment
fn fs_downsample_first(in: fs::FullscreenVertexOutput, @builtin(view_index) view: u32) -> @location(0) vec4<f32> {
    var groups = sample_13_groups(in.uv, view, true);
#else
@fragment
fn fs_downsample_first(in: fs::FullscreenVertexOutput) -> @location(0) vec4<f32> {
    var groups = sample_13_groups(in.uv, 0u, true);
#endif
    groups.g0 *= bm::karis_average(groups.g0);
    groups.g1 *= bm::karis_average(groups.g1);
    groups.g2 *= bm::karis_average(groups.g2);
    groups.g3 *= bm::karis_average(groups.g3);
    groups.g4 *= bm::karis_average(groups.g4);
    var sample = groups.g0 + groups.g1 + groups.g2 + groups.g3 + groups.g4;
    if (uniforms.threshold_precomputations.x > 0.0) {
        sample = bm::soft_threshold(sample, uniforms.threshold_precomputations);
    }
    return vec4<f32>(bm::positive_bloom_source(sample), 1.0);
}

#ifdef MULTIVIEW
@fragment
fn fs_downsample(in: fs::FullscreenVertexOutput, @builtin(view_index) view: u32) -> @location(0) vec4<f32> {
    return vec4<f32>(sample_plain_13_tap(in.uv, view), 1.0);
}
#else
@fragment
fn fs_downsample(in: fs::FullscreenVertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(sample_plain_13_tap(in.uv, 0u), 1.0);
}
#endif

#ifdef MULTIVIEW
@fragment
fn fs_upsample(in: fs::FullscreenVertexOutput, @builtin(view_index) view: u32) -> @location(0) vec4<f32> {
    return vec4<f32>(sample_tent_3x3(in.uv, view), 1.0);
}
#else
@fragment
fn fs_upsample(in: fs::FullscreenVertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(sample_tent_3x3(in.uv, 0u), 1.0);
}
#endif

#ifdef MULTIVIEW
@fragment
fn fs_composite(in: fs::FullscreenVertexOutput, @builtin(view_index) view: u32) -> @location(0) vec4<f32> {
    let scene = textureSample(src_texture, src_sampler, in.uv, view);
    let bloom = textureSample(bloom_texture, src_sampler, in.uv, view).rgb;
#else
@fragment
fn fs_composite(in: fs::FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let scene = textureSample(src_texture, src_sampler, in.uv, 0u);
    let bloom = textureSample(bloom_texture, src_sampler, in.uv, 0u).rgb;
#endif
    let rgb = bm::composite(
        scene.rgb,
        bloom,
        uniforms.threshold_precomputations,
        uniforms.intensity,
        uniforms.energy_conserving,
    );
    return hdr::scene_color(rgb, scene.a);
}
