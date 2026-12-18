//! Copy exact texels between a camera viewport and its host render texture.

#import renderide::core::fullscreen as fs

@group(0) @binding(0) var<uniform> source_offset: vec2<i32>;
@group(0) @binding(1) var source_color: texture_2d<f32>;
@group(0) @binding(2) var source_depth: texture_depth_2d;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> fs::FullscreenClipOutput {
    return fs::vertex_clip_main(index);
}

@fragment
fn fs_color(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(source_color, vec2<i32>(pos.xy) + source_offset, 0);
}

@fragment
fn fs_depth(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
    return textureLoad(source_depth, vec2<i32>(pos.xy) + source_offset, 0);
}
