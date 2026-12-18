//! Shared unit-box volume ray helpers.

#define_import_path renderide::material::volume_box

#import renderide::draw::types as dt
#import renderide::frame::globals as rg

struct LocalSegment {
    start: vec3<f32>,
    end: vec3<f32>,
    camera: vec3<f32>,
    dir: vec3<f32>,
    distance: f32,
}

const UNIT_BOX_HALF_EXTENT: f32 = 0.5;
const VOLUME_EPSILON: f32 = 0.000001;

fn distance_sqr(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let v = a - b;
    return dot(v, v);
}

fn safe_normalize_or(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len = length(v);
    if (len <= VOLUME_EPSILON) {
        return fallback;
    }
    return v / len;
}

fn safe_divisor(v: f32) -> f32 {
    if (abs(v) <= VOLUME_EPSILON) {
        return select(-VOLUME_EPSILON, VOLUME_EPSILON, v >= 0.0);
    }
    return v;
}

fn clamp_volume_source_rgb(color: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(clamp(color.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), color.a);
}

// The camera is at t = 0 and the rasterized back face at t = 1.
fn ray_axis_interval(origin: f32, dir: f32) -> vec2<f32> {
    if (abs(dir) <= VOLUME_EPSILON) {
        if (abs(origin) > UNIT_BOX_HALF_EXTENT) {
            return vec2<f32>(1.0, 0.0);
        }
        return vec2<f32>(0.0, 1.0);
    }

    let t0 = (-UNIT_BOX_HALF_EXTENT - origin) / dir;
    let t1 = (UNIT_BOX_HALF_EXTENT - origin) / dir;
    return vec2<f32>(min(t0, t1), max(t0, t1));
}

fn ray_unit_cube_interval(origin: vec3<f32>, dir: vec3<f32>) -> vec2<f32> {
    let x = ray_axis_interval(origin.x, dir.x);
    let y = ray_axis_interval(origin.y, dir.y);
    let z = ray_axis_interval(origin.z, dir.z);
    return vec2<f32>(max(max(x.x, y.x), z.x), min(min(x.y, y.y), z.y));
}

fn world_to_object_position(draw: dt::PerDrawUniforms, world_pos: vec3<f32>) -> vec3<f32> {
    let local_from_world_linear = transpose(draw.normal_matrix);
    return local_from_world_linear * (world_pos - draw.model[3].xyz);
}

fn object_to_world_position(draw: dt::PerDrawUniforms, local_pos: vec3<f32>) -> vec3<f32> {
    return (draw.model * vec4<f32>(local_pos, 1.0)).xyz;
}

fn local_ray_origin(
    draw: dt::PerDrawUniforms,
    local_back_face: vec3<f32>,
    part_depth: f32,
    view_layer: u32,
) -> vec3<f32> {
    if (rg::view_is_orthographic(view_layer)) {
        // Parallel rays start on the camera plane directly in front of this fragment.
        let to_plane = rg::orthographic_view_dir_for_view(view_layer) * part_depth;
        return local_back_face + transpose(draw.normal_matrix) * to_plane;
    }
    return world_to_object_position(draw, rg::camera_world_pos_for_view(view_layer));
}

fn object_scale(draw: dt::PerDrawUniforms) -> vec3<f32> {
    return vec3<f32>(
        length(draw.model[0].xyz),
        length(draw.model[1].xyz),
        length(draw.model[2].xyz),
    );
}

fn depth_end_ratio(scene_depth: f32, part_depth: f32) -> f32 {
    // Linear depth is view-space Z. Its ratio clips the ray even at oblique angles.
    return clamp(scene_depth / max(part_depth, VOLUME_EPSILON), 0.0, 1.0);
}

fn local_depth_limited_segment(
    draw: dt::PerDrawUniforms,
    local_back_face: vec3<f32>,
    scene_depth: f32,
    part_depth: f32,
    view_layer: u32,
) -> LocalSegment {
    let camera = local_ray_origin(draw, local_back_face, part_depth, view_layer);
    let ray = local_back_face - camera;
    let interval = ray_unit_cube_interval(camera, ray);
    let entry = clamp(interval.x, 0.0, 1.0);
    let exit = clamp(interval.y, 0.0, depth_end_ratio(scene_depth, part_depth));
    let start = mix(camera, local_back_face, entry);
    let end = mix(camera, local_back_face, exit);
    let dir = safe_normalize_or(ray, vec3<f32>(0.0, 0.0, 1.0));
    // A miss or an occluder before entry must never accumulate a reversed segment.
    let dist = max(exit - entry, 0.0) * length(ray);
    return LocalSegment(start, end, camera, dir, dist);
}

fn world_segment_length(draw: dt::PerDrawUniforms, segment: LocalSegment) -> f32 {
    let start = object_to_world_position(draw, segment.start);
    let end = object_to_world_position(draw, segment.end);
    return distance(start, end);
}
