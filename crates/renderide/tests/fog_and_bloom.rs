//! GPU-independent regression checks for fog intervals and HDR post-processing.

use std::fs;
use std::path::Path;

use glam::{Mat4, Vec3, vec3};
use half::f16;
use naga::valid::{Capabilities, ValidationFlags, Validator};

fn validate_variants(stem: &str) -> Result<(), String> {
    let package = Path::new(env!("RENDERIDE_SHADER_PACKAGE_DIR_DEFAULT"));
    for variant in ["default", "multiview"] {
        let name = format!("{stem}_{variant}.wgsl");
        let source = fs::read_to_string(package.join(&name)).map_err(|e| format!("{name} {e}"))?;
        let module = naga::front::wgsl::parse_str(&source)
            .map_err(|e| format!("{name} {}", e.emit_to_string(&source)))?;
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .map_err(|e| format!("{name} {}", e.emit_to_string(&source)))?;
    }
    Ok(())
}

#[test]
fn fog_uses_the_same_clipped_segment_in_both_spaces() -> Result<(), String> {
    validate_variants("fogboxvolume")?;
    validate_variants("volumeunlit")?;
    let fog = include_str!("../shaders/materials/fogboxvolume.wgsl");
    let volume = include_str!("../shaders/modules/material/volume_box.wgsl");
    assert!(fog.contains("vol::world_segment_length(draw, segment)"));
    assert!(volume.contains("ray_unit_cube_interval(camera, ray)"));
    assert!(volume.contains("max(exit - entry, 0.0)"));
    assert!(volume.contains("object_to_world_position(draw, segment.start)"));
    assert!(volume.contains("object_to_world_position(draw, segment.end)"));
    Ok(())
}

// Reference camera looking down -Z. Parameterize the local ray so t = 1 at the back face.
fn fog_length(model: Mat4, origin: Vec3, back: Vec3, depth: f32) -> Option<f32> {
    let camera = model.inverse().transform_point3(origin);
    let ray = back - camera;
    let back_depth = -model.transform_point3(back).z;
    let mut entry = 0.0_f32;
    let mut exit = (depth / back_depth).clamp(0.0, 1.0);
    for axis in 0..3 {
        if ray[axis].abs() <= 1e-6 {
            if camera[axis].abs() > 0.5 {
                return None;
            }
            continue;
        }
        let t0 = (-0.5 - camera[axis]) / ray[axis];
        let t1 = (0.5 - camera[axis]) / ray[axis];
        entry = entry.max(t0.min(t1));
        exit = exit.min(t0.max(t1));
    }
    if entry >= exit {
        return None;
    }
    let start = model.transform_point3(camera + ray * entry);
    let end = model.transform_point3(camera + ray * exit);
    Some(start.distance(end))
}

#[test]
fn fog_stops_at_the_wall_or_box_exit_whichever_is_nearer() {
    let scale = Mat4::from_scale(vec3(4.0, 3.0, 2.0));
    let model = Mat4::from_translation(vec3(0.0, 0.0, -6.0)) * scale;
    let back = vec3(0.0, 0.0, -0.5);
    assert_eq!(fog_length(model, Vec3::ZERO, back, 4.0), None);
    assert_eq!(fog_length(model, Vec3::ZERO, back, 5.0), None);
    let miss = vec3(0.51, 0.0, -0.5);
    assert_eq!(fog_length(model, vec3(2.04, 0.0, 0.0), miss, 30.0), None);
    for (depth, expected) in [(6.0, 1.0), (30.0, 2.0)] {
        let length = fog_length(model, Vec3::ZERO, back, depth).expect("visible box");
        assert!((length - expected).abs() < 1e-5);
    }
    // Camera inside the volume.
    assert_eq!(fog_length(scale, Vec3::ZERO, back, 30.0), Some(1.0));
    // On a 3:4:5 ray one meter of view depth spans 1.25 meters in world space.
    let offset = vec3(4.5, 0.0, 0.0);
    let shifted = Mat4::from_translation(offset) * model;
    let oblique = fog_length(shifted, Vec3::ZERO, vec3(0.1875, 0.0, -0.5), 6.0);
    assert!((oblique.expect("oblique ray") - 1.25).abs() < 1e-5);
    let parallel = fog_length(shifted, offset, back, 6.0).expect("orthographic ray");
    assert!((parallel - 1.0).abs() < 1e-5);
}

#[test]
fn exposure_and_bloom_guard_taps_and_scene_writes() -> Result<(), String> {
    validate_variants("auto_exposure_apply")?;
    validate_variants("bloom")?;
    let exposure = include_str!("../shaders/passes/post/auto_exposure_apply.wgsl");
    let bloom = include_str!("../shaders/passes/post/bloom.wgsl");
    let math = include_str!("../shaders/modules/post/bloom_math.wgsl");
    let hdr = include_str!("../shaders/modules/post/hdr.wgsl");
    assert!(exposure.contains("return hdr::scene_color("));
    assert!(bloom.contains("return hdr::scene_color("));
    assert_eq!(bloom.matches("group_sum(").count(), 6);
    assert!(bloom.contains("sample_13_groups(in.uv, view, true)"));
    assert!(bloom.contains("sample_13_groups(in.uv, 0u, true)"));
    assert!(bloom.contains("sample_13_groups(uv, view, false)"));
    assert!(hdr.contains("const F16_MAX: f32 = 65504.0"));
    assert!(hdr.contains("const F32_INFINITY_BITS: u32 = 0x7f800000u"));
    assert!(math.contains("bitcast<vec3<u32>>(color) < vec3<u32>(hdr::F32_INFINITY_BITS)"));
    assert_eq!(
        bloom
            .matches("bm::positive_bloom_source(textureSample(")
            .count(),
        13 + 9
    );
    Ok(())
}

fn finite_or_zero(x: f32) -> f32 {
    let mask = f32::INFINITY.to_bits();
    if x.to_bits() & mask == mask { 0.0 } else { x }
}

fn bloom_tap(x: f32) -> f32 {
    if x.to_bits() < f32::INFINITY.to_bits() {
        x.min(f16::MAX.to_f32())
    } else {
        0.0
    }
}

#[test]
fn signed_scene_and_positive_bloom_classify_every_half_float() {
    for bits in 0..=u16::MAX {
        let x = f16::from_bits(bits).to_f32();
        let expected = if x.is_finite() { x } else { 0.0 };
        assert_eq!(finite_or_zero(x), expected);
        assert_eq!(bloom_tap(x), expected.max(0.0));
    }
}

fn scene_write(color: Vec3) -> Vec3 {
    let limit = f16::MAX.to_f32();
    color.map(|x| f16::from_f32(finite_or_zero(x).clamp(-limit, limit)).to_f32())
}

#[test]
fn bright_exposure_and_additive_bloom_stay_finite_in_half_float() {
    let limit = f16::MAX.to_f32();
    let exposed = vec3(4096.0, -4096.0, 0.25) * 32.0;
    assert!(f16::from_f32(exposed.x).is_infinite());
    let scene = scene_write(exposed);
    assert_eq!(scene, vec3(limit, -limit, 8.0));
    let composite = scene_write(scene + vec3(256.0, 0.0, 0.5));
    assert_eq!(composite, vec3(limit, -limit, 8.5));
}

#[test]
fn invalid_taps_cannot_poison_a_karis_group() {
    let bad = vec3(f32::INFINITY, f32::NAN, f32::NEG_INFINITY);
    let taps = [bad, vec3(8.0, 4.0, -1.0), Vec3::ONE, Vec3::ONE];
    let group = taps.map(|tap| tap.map(bloom_tap)).into_iter().sum::<Vec3>() * (0.5 / 4.0);
    assert_eq!(group, vec3(1.25, 0.75, 0.25));
    let karis = group / (1.0 + group.dot(vec3(0.2126, 0.7152, 0.0722)) / 4.0);
    assert!(karis.is_finite() && karis.min_element() > 0.0);
    let mixed = vec3(8.0, f32::NAN, -1.0).map(finite_or_zero);
    let energy = scene_write(mixed + 0.5 * (karis - mixed.max(Vec3::ZERO)));
    assert!(energy.is_finite() && energy.y > 0.0 && energy.z < 0.0);
}

// Grayscale reference for the first downsample, before the optional threshold.
fn first_bloom_sample(taps: [f32; 13], limit: bool) -> f32 {
    let [a, b, c, d, e, f, g, h, i, j, k, l, m] = taps;
    let group = |[a, b, c, d]: [f32; 4], weight: f32| {
        let bounded = |tap: f32, neighbor: f32| {
            if limit {
                tap.min(2.0 * neighbor + 4.0)
            } else {
                tap
            }
        };
        let ab = a.max(b);
        let cd = c.max(d);
        let sum = bounded(a, b.max(cd))
            + bounded(b, a.max(cd))
            + bounded(c, d.max(ab))
            + bounded(d, c.max(ab));
        let x = sum * (weight / 4.0);
        x / (1.0 + x / 4.0)
    };
    group([a, b, d, e], 0.125)
        + group([b, c, e, f], 0.125)
        + group([d, e, g, h], 0.125)
        + group([e, f, h, i], 0.125)
        + group([j, k, l, m], 0.5)
}

#[test]
fn isolated_bloom_peaks_stay_bounded_as_the_sampling_grid_moves() {
    let mut taps = [0.0; 13];
    taps[4] = f16::MAX.to_f32();
    assert!(first_bloom_sample(taps, false) > 15.9);
    for index in 0..13 {
        taps.fill(0.0);
        taps[index] = f16::MAX.to_f32();
        assert!(first_bloom_sample(taps, true) <= 0.5);
    }
    // Bilinear sampling can hit both the center and an inner diagonal at once.
    for step in 0..=64 {
        let t = step as f32 / 64.0;
        taps.fill(0.0);
        taps[4] = f16::MAX.to_f32() * (1.0 - t).powi(2);
        taps[9] = f16::MAX.to_f32() * t.powi(2);
        assert!(first_bloom_sample(taps, true) < 1.0);
    }
    for scene in [[32.0; 13], std::array::from_fn(|i| i as f32 / 3.0)] {
        assert_eq!(
            first_bloom_sample(scene, true),
            first_bloom_sample(scene, false)
        );
    }
}
