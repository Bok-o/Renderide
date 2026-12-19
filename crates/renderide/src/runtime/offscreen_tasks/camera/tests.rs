//! Camera render-task readback and packing tests.

use glam::{IVec2, Vec3};

use crate::scene::{RenderSpaceId, SceneCoordinator};

use super::super::cube_capture::{CubeCaptureBasisMode, CubeCaptureExtent, CubeCaptureFace};
use super::super::readback::LinearTextureReadbackPlan;
use super::super::{CaptureBudget, MAX_CAPTURE_RESULT_BYTES};
use super::result_write::{output_byte_count, pack_rgba8_to_host_buffer};
use super::*;

#[test]
fn readback_waits_for_the_busy_driver_to_submit_both_graph_and_copy() {
    use crate::gpu::GpuQueueAccessGate;
    use crate::gpu::driver_thread::{DriverSubmitKind, DriverThread, SubmitBatch};

    let (device, queue) = wgpu::Device::noop(&Default::default());
    let gate = GpuQueueAccessGate::new();
    let driver = DriverThread::new(
        Arc::new(queue),
        gate.clone(),
        Default::default(),
        Default::default(),
    )
    .expect("spawn driver");
    let enqueue = |submit_kind| {
        let encoder = device.create_command_encoder(&Default::default());
        driver
            .submit(SubmitBatch {
                submit_kind,
                command_buffers: vec![encoder.finish()],
                retained_resources: GpuRetainedResources::new(),
                surface_texture: None,
                on_submitted_work_done: Vec::new(),
                frame_timing: None,
                frame_bracket_readback: None,
                wait: None,
                xr_finalize: None,
                frame_seq: 0,
            })
            .expect("accepted batch")
    };
    // Hold the same gate as an upload so neither submission can race ahead of the test.
    let busy = gate.lock();
    let graph = enqueue(DriverSubmitKind::PrimaryRender);
    let copy = enqueue(DriverSubmitKind::BackgroundGpuWork);
    assert!(!driver.is_submit_done(graph));
    assert!(!driver.is_submit_done(copy));
    await_readback_submit(
        Some(copy),
        |token| driver.is_submit_done(token),
        || {
            drop(busy);
            driver.flush()
        },
    )
    .expect("copy submitted during flush");
    assert!(driver.is_submit_done(graph));
    assert!(driver.is_submit_done(copy));
    await_readback_submit(
        Some(copy),
        |token| driver.is_submit_done(token),
        || panic!("completed copy should not wait on later batches"),
    )
    .expect("copy already submitted");
}

#[test]
fn readback_rejects_missing_and_incomplete_submissions_before_mapping() {
    let rejected = await_readback_submit(
        None,
        |_| panic!("no token was issued"),
        || panic!("a flush cannot recover a rejected submission"),
    );
    assert!(matches!(rejected, Err(CameraReadbackError::SubmitRejected)));

    let copy = SubmitToken::new(2);
    let pending = await_readback_submit(Some(copy), |_| false, || Ok(()));
    assert!(matches!(
        pending,
        Err(CameraReadbackError::Driver(DriverWaitError::NotReady))
    ));
    for error in [DriverWaitError::NotReady, DriverWaitError::Failed] {
        let failed = await_readback_submit(Some(copy), |_| false, || Err(error));
        assert!(matches!(failed, Err(CameraReadbackError::Driver(e)) if e == error));
    }
}

#[test]
fn map_timeout_is_a_camera_task_failure() {
    assert!(matches!(
        CameraReadbackError::from(AwaitBufferMapError::Timeout),
        CameraReadbackError::ReadbackTimeout
    ));
}

#[test]
fn camera_render_tasks_use_master_msaa_policy() {
    assert_eq!(
        RenderPathProfile::camera_readback(ViewPostProcessing::disabled()).sample_count_policy(),
        crate::render_graph::compiled::RenderPathSampleCountPolicy::MasterMsaa
    );
}

#[test]
fn camera360_requests_use_fov_threshold() {
    let regular = CameraRenderParameters {
        fov: 179.999,
        ..Default::default()
    };
    let camera360_min = CameraRenderParameters {
        fov: 180.0,
        ..Default::default()
    };
    let camera360_full = CameraRenderParameters {
        fov: 360.0,
        ..Default::default()
    };

    assert!(!camera360::camera_render_parameters_request_camera360(
        &regular
    ));
    assert!(camera360::camera_render_parameters_request_camera360(
        &camera360_min
    ));
    assert!(camera360::camera_render_parameters_request_camera360(
        &camera360_full
    ));
}

#[test]
fn camera_rejects_oversized_results_even_with_a_large_enough_descriptor() {
    let limits = camera_test_limits(16_384, u64::MAX);
    let mut parameters = CameraRenderParameters {
        resolution: IVec2::new(16_384, 8192),
        texture_format: TextureFormat::RGBA32,
        fov: 360.0,
        ..Default::default()
    };
    assert!(matches!(
        plan_camera_output(&parameters, 512 * 1024 * 1024, &limits),
        Err(CameraReadbackError::ResultTooLarge { .. })
    ));
    parameters.resolution = IVec2::new(16, 16);
    parameters.fov = 90.0;
    assert!(matches!(
        plan_camera_output(&parameters, MAX_CAPTURE_RESULT_BYTES + 1, &limits),
        Err(CameraReadbackError::ResultTooLarge { .. })
    ));
    assert!(plan_camera_output(&parameters, MAX_CAPTURE_RESULT_BYTES, &limits).is_ok());
    assert!(matches!(
        plan_camera_output(&parameters, 1023, &limits),
        Err(CameraReadbackError::ResultDescriptorTooSmall { required: 1024, .. })
    ));
}

fn camera_test_limits(max_dimension: u32, max_buffer_size: u64) -> GpuLimits {
    GpuLimits::synthetic_for_tests(
        wgpu::Limits {
            max_texture_dimension_2d: max_dimension,
            max_buffer_size,
            ..Default::default()
        },
        wgpu::Features::empty(),
        Default::default(),
    )
}

#[test]
fn camera360_budget_includes_all_faces_and_projection_even_for_rgb24() {
    let limits = camera_test_limits(16_384, u64::MAX);
    for (width, height, fits) in [(4096, 2048, true), (8192, 4096, false)] {
        let parameters = CameraRenderParameters {
            resolution: IVec2::new(width, height),
            texture_format: TextureFormat::RGB24,
            fov: 360.0,
            ..Default::default()
        };
        let output = plan_camera_output(&parameters, width * height * 3, &limits).unwrap();
        let face = camera360::camera360_face_size_for_extent(output.extent).unwrap();
        let cube = CubeCaptureExtent::new(face, 1);
        assert_eq!(
            CaptureBudget::standard(output.allocation_bytes)
                .check(cube.target_bytes(CAMERA_TASK_COLOR_FORMAT))
                .is_ok(),
            fits
        );
    }
}

#[test]
fn camera_plan_rejects_device_and_aggregate_limits_before_allocating() {
    let mut parameters = CameraRenderParameters {
        resolution: IVec2::new(65, 1),
        texture_format: TextureFormat::RGBA32,
        ..Default::default()
    };
    assert!(matches!(
        plan_camera_output(&parameters, 260, &camera_test_limits(64, u64::MAX)),
        Err(CameraReadbackError::ExtentExceedsLimit { .. })
    ));
    assert!(matches!(
        plan_camera_output(&parameters, 260, &camera_test_limits(65, 511)),
        Err(CameraReadbackError::ReadbackBufferTooLarge { size: 512, .. })
    ));
    parameters.resolution = IVec2::new(8192, 8192);
    assert!(matches!(
        plan_camera_output(
            &parameters,
            MAX_CAPTURE_RESULT_BYTES,
            &camera_test_limits(8192, u64::MAX)
        ),
        Err(CameraReadbackError::Budget(_))
    ));
}

#[test]
fn camera360_face_size_matches_output_texel_budget() {
    assert_eq!(
        camera360::camera360_face_size_for_extent(CameraTaskExtent {
            width: 3840,
            height: 2160
        })
        .expect("face size"),
        2048
    );
    assert_eq!(
        camera360::camera360_face_size_for_extent(CameraTaskExtent {
            width: 6,
            height: 1
        })
        .expect("face size"),
        1
    );
    assert_eq!(
        camera360::camera360_face_size_for_extent(CameraTaskExtent {
            width: 48,
            height: 32
        })
        .expect("face size"),
        16
    );
}

#[test]
fn camera360_uses_copied_cubemap_basis_for_face_captures() {
    assert_eq!(
        camera360::CAMERA360_CUBE_BASIS_MODE,
        CubeCaptureBasisMode::Camera360Copied
    );
    assert_eq!(
        CubeCaptureFace::PosY
            .basis_for(camera360::CAMERA360_CUBE_BASIS_MODE)
            .right,
        Vec3::NEG_X
    );
    assert_ne!(
        CubeCaptureFace::PosY
            .basis_for(camera360::CAMERA360_CUBE_BASIS_MODE)
            .right,
        CubeCaptureFace::PosY.basis().right
    );
}

#[test]
fn readback_layout_removes_row_padding_contract() {
    let layout = LinearTextureReadbackPlan::new(
        wgpu::Extent3d {
            width: 17,
            height: 3,
            depth_or_array_layers: 1,
        },
        RGBA8_BYTES_PER_PIXEL as u32,
        4096,
    )
    .expect("layout");

    assert_eq!(
        layout.copy_buffer_layout().bytes_per_row,
        Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
    );
    assert_eq!(
        layout.buffer_size(),
        u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * 3
    );
}

#[test]
fn copy_padded_rows_to_tight_strips_padding() {
    let layout = LinearTextureReadbackPlan::new(
        wgpu::Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 1,
        },
        RGBA8_BYTES_PER_PIXEL as u32,
        1024,
    )
    .expect("layout");
    let mut padded = vec![0u8; layout.buffer_size() as usize];
    padded[0..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
    padded[256..264].copy_from_slice(&[10, 11, 12, 13, 14, 15, 16, 17]);

    let tight = layout
        .copy_mapped_rows_to_tight(&padded)
        .expect("copy rows");

    assert_eq!(
        tight,
        vec![1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17]
    );
}

#[test]
fn copy_padded_rows_to_tight_rejects_short_mapping() {
    let layout = LinearTextureReadbackPlan::new(
        wgpu::Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 1,
        },
        RGBA8_BYTES_PER_PIXEL as u32,
        1024,
    )
    .expect("layout");
    let err = CameraReadbackError::from(
        layout
            .copy_mapped_rows_to_tight(&[0u8; 511])
            .expect_err("short mapping"),
    );

    assert!(matches!(
        err,
        CameraReadbackError::MappedReadbackTooSmall {
            required: 512,
            actual: 511
        }
    ));
}

#[test]
fn pack_rgba8_preserves_rows_and_converts_formats() {
    let extent = CameraTaskExtent {
        width: 2,
        height: 2,
    };
    let rgba = [
        10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33, 40, 41, 42, 43,
    ];

    let mut argb = vec![0; 16];
    pack_rgba8_to_host_buffer(&rgba, extent, CameraTaskOutputFormat::Argb32, &mut argb)
        .expect("argb pack");
    assert_eq!(
        argb,
        vec![
            13, 10, 11, 12, 23, 20, 21, 22, 33, 30, 31, 32, 43, 40, 41, 42
        ]
    );

    let mut rgba_out = vec![0; 16];
    pack_rgba8_to_host_buffer(&rgba, extent, CameraTaskOutputFormat::Rgba32, &mut rgba_out)
        .expect("rgba pack");
    assert_eq!(
        rgba_out,
        vec![
            10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33, 40, 41, 42, 43
        ]
    );

    let mut bgra = vec![0; 16];
    pack_rgba8_to_host_buffer(&rgba, extent, CameraTaskOutputFormat::Bgra32, &mut bgra)
        .expect("bgra pack");
    assert_eq!(
        bgra,
        vec![
            12, 11, 10, 13, 22, 21, 20, 23, 32, 31, 30, 33, 42, 41, 40, 43
        ]
    );

    let mut rgb = vec![0; 12];
    pack_rgba8_to_host_buffer(&rgba, extent, CameraTaskOutputFormat::Rgb24, &mut rgb)
        .expect("rgb pack");
    assert_eq!(rgb, vec![10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42]);
}

#[test]
fn pack_rgba8_rejects_small_source_without_touching_destination() {
    let extent = CameraTaskExtent {
        width: 2,
        height: 1,
    };
    let mut dst = [9u8; 8];

    let err = pack_rgba8_to_host_buffer(
        &[1, 2, 3, 4, 5, 6, 7],
        extent,
        CameraTaskOutputFormat::Rgba32,
        &mut dst,
    )
    .expect_err("small rgba source");

    assert!(matches!(
        err,
        CameraReadbackError::ResultDescriptorTooSmall {
            required: 8,
            actual: 7
        }
    ));
    assert_eq!(dst, [9u8; 8]);
}

#[test]
fn pack_rgba8_rejects_small_destination_without_writing_past_end() {
    let extent = CameraTaskExtent {
        width: 2,
        height: 1,
    };
    let rgba = [1, 2, 3, 4, 5, 6, 7, 8];
    let mut dst = [9u8; 7];

    let error = pack_rgba8_to_host_buffer(&rgba, extent, CameraTaskOutputFormat::Rgba32, &mut dst)
        .expect_err("small dst must fail");

    assert!(matches!(
        error,
        CameraReadbackError::ResultDescriptorTooSmall {
            required: 8,
            actual: 7
        }
    ));
    assert_eq!(dst, [9u8; 7]);
}

#[test]
fn task_extent_accepts_positive_dimensions() {
    let parameters = CameraRenderParameters {
        resolution: IVec2::new(4096, 2048),
        ..Default::default()
    };

    let extent = CameraTaskExtent::from_parameters(&parameters).expect("valid extent");

    assert_eq!(
        extent,
        CameraTaskExtent {
            width: 4096,
            height: 2048
        }
    );
    assert_eq!(extent.tuple(), (4096, 2048));
}

#[test]
fn task_extent_rejects_invalid_dimensions() {
    let parameters = CameraRenderParameters {
        resolution: IVec2::new(-1, 4),
        ..Default::default()
    };

    assert!(matches!(
        CameraTaskExtent::from_parameters(&parameters),
        Err(CameraReadbackError::InvalidExtent {
            width: -1,
            height: 4
        })
    ));
}

#[test]
fn task_extent_rejects_zero_dimensions() {
    for resolution in [IVec2::new(0, 4), IVec2::new(4, 0)] {
        let parameters = CameraRenderParameters {
            resolution,
            ..Default::default()
        };

        assert!(matches!(
            CameraTaskExtent::from_parameters(&parameters),
            Err(CameraReadbackError::InvalidExtent { .. })
        ));
    }
}

#[test]
fn compute_readback_layout_rejects_zero_extent() {
    let err = CameraReadbackError::from(
        LinearTextureReadbackPlan::new(
            wgpu::Extent3d {
                width: 0,
                height: 1,
                depth_or_array_layers: 1,
            },
            RGBA8_BYTES_PER_PIXEL as u32,
            4096,
        )
        .expect_err("zero width"),
    );

    assert!(matches!(
        err,
        CameraReadbackError::InvalidExtent {
            width: 0,
            height: 1
        }
    ));
}

#[test]
fn compute_readback_layout_rejects_buffers_above_limit() {
    let err = CameraReadbackError::from(
        LinearTextureReadbackPlan::new(
            wgpu::Extent3d {
                width: 64,
                height: 2,
                depth_or_array_layers: 1,
            },
            RGBA8_BYTES_PER_PIXEL as u32,
            255,
        )
        .expect_err("buffer over limit"),
    );

    assert!(matches!(
        err,
        CameraReadbackError::ReadbackBufferTooLarge { size, max: 255 }
            if size > 255
    ));
}

#[test]
fn output_byte_count_detects_overflow() {
    let err = output_byte_count(
        CameraTaskExtent {
            width: u32::MAX,
            height: u32::MAX,
        },
        CameraTaskOutputFormat::Rgba32,
    )
    .expect_err("overflow");

    assert!(matches!(err, CameraReadbackError::OutputByteCountOverflow));
}

#[test]
fn draw_filter_keeps_excludes_with_only_render_list() {
    let task = CameraRenderTask {
        only_render_list: vec![1, 2],
        exclude_render_list: vec![3],
        ..Default::default()
    };

    let filter = draw_filter_from_camera_render_task(&task);

    assert!(filter.only.as_ref().is_some_and(|only| only.contains(&1)));
    assert_eq!(filter.exclude.len(), 1);
    assert!(filter.exclude.contains(&3));
}

#[test]
fn draw_filter_uses_excludes_when_only_list_is_empty() {
    let task = CameraRenderTask {
        exclude_render_list: vec![7, 9, 7],
        ..Default::default()
    };

    let filter = draw_filter_from_camera_render_task(&task);

    assert!(filter.only.is_none());
    assert_eq!(filter.exclude.len(), 2);
    assert!(filter.exclude.contains(&7));
    assert!(filter.exclude.contains(&9));
}

#[test]
fn camera_render_task_scope_tracks_only_render_list() {
    let space = RenderSpaceId(9);
    let all_active_task = CameraRenderTask::default();
    let selective_task = CameraRenderTask {
        only_render_list: vec![1],
        ..Default::default()
    };

    assert_eq!(
        camera_render_task_scope(&all_active_task, space),
        ViewRenderSpaceScope::AllActive
    );
    assert_eq!(
        camera_render_task_scope(&selective_task, space),
        ViewRenderSpaceScope::single(space)
    );
}

#[test]
fn camera_render_task_space_rejects_inactive_spaces() {
    let mut scene = SceneCoordinator::new();
    let space = RenderSpaceId(11);
    scene.test_seed_space_identity_worlds(space, Vec::new(), Vec::new());
    scene.test_set_space_active(space, false);

    let Err(error) = active_camera_task_space(&scene, space.0) else {
        panic!("inactive render space must reject camera render task");
    };

    assert!(matches!(
        error,
        CameraReadbackError::InactiveRenderSpace(11)
    ));
}

#[test]
fn camera_task_layer_policy_uses_render_private_ui_parameter() {
    let public = CameraRenderParameters {
        render_private_ui: false,
        ..Default::default()
    };
    let private = CameraRenderParameters {
        render_private_ui: true,
        ..Default::default()
    };

    assert_eq!(
        camera_render_task_layer_policy(&public),
        ViewLayerPolicy::camera(false)
    );
    assert_eq!(
        camera_render_task_layer_policy(&private),
        ViewLayerPolicy::camera(true)
    );
}

#[test]
fn output_format_accepts_initial_cpu_formats() {
    assert_eq!(
        CameraTaskOutputFormat::from_texture_format(TextureFormat::ARGB32),
        Some(CameraTaskOutputFormat::Argb32)
    );
    assert_eq!(
        CameraTaskOutputFormat::from_texture_format(TextureFormat::RGBA32),
        Some(CameraTaskOutputFormat::Rgba32)
    );
    assert_eq!(
        CameraTaskOutputFormat::from_texture_format(TextureFormat::BGRA32),
        Some(CameraTaskOutputFormat::Bgra32)
    );
    assert_eq!(
        CameraTaskOutputFormat::from_texture_format(TextureFormat::RGB24),
        Some(CameraTaskOutputFormat::Rgb24)
    );
    assert_eq!(
        CameraTaskOutputFormat::from_texture_format(TextureFormat::RGBAHalf),
        None
    );
}

#[test]
fn output_format_reports_expected_byte_widths() {
    assert_eq!(CameraTaskOutputFormat::Argb32.bytes_per_pixel(), 4);
    assert_eq!(CameraTaskOutputFormat::Rgba32.bytes_per_pixel(), 4);
    assert_eq!(CameraTaskOutputFormat::Bgra32.bytes_per_pixel(), 4);
    assert_eq!(CameraTaskOutputFormat::Rgb24.bytes_per_pixel(), 3);
}

#[test]
fn alpha_coverage_repair_only_runs_for_alpha_outputs() {
    assert!(CameraTaskOutputFormat::Argb32.needs_alpha_coverage_repair());
    assert!(CameraTaskOutputFormat::Rgba32.needs_alpha_coverage_repair());
    assert!(CameraTaskOutputFormat::Bgra32.needs_alpha_coverage_repair());
    assert!(!CameraTaskOutputFormat::Rgb24.needs_alpha_coverage_repair());
}

#[test]
fn alpha_coverage_uses_reverse_z_clear_contract() {
    assert!(!alpha_coverage::depth_marks_coverage(
        crate::gpu::MAIN_FORWARD_DEPTH_CLEAR
    ));
    assert!(!alpha_coverage::depth_marks_coverage(f32::NAN));
    assert!(alpha_coverage::depth_marks_coverage(
        crate::gpu::MAIN_FORWARD_DEPTH_CLEAR + f32::EPSILON
    ));
    assert!(alpha_coverage::depth_marks_coverage(1.0));
}

#[test]
fn camera_render_task_post_processing_policy_matches_host_parameters() {
    let disabled = CameraRenderParameters {
        post_processing: false,
        screen_space_reflections: true,
        ..Default::default()
    };
    let disabled_policy = camera_render_task_post_processing(&disabled);

    assert_eq!(disabled_policy, ViewPostProcessing::disabled());

    let enabled_without_ssr = CameraRenderParameters {
        post_processing: true,
        screen_space_reflections: false,
        ..Default::default()
    };
    let enabled_without_ssr_policy = camera_render_task_post_processing(&enabled_without_ssr);

    assert_eq!(
        enabled_without_ssr_policy,
        ViewPostProcessing::new(true, false, false)
    );

    let enabled_with_ssr = CameraRenderParameters {
        post_processing: true,
        screen_space_reflections: true,
        ..Default::default()
    };
    let enabled_with_ssr_policy = camera_render_task_post_processing(&enabled_with_ssr);

    assert_eq!(
        enabled_with_ssr_policy,
        ViewPostProcessing::new(true, true, false)
    );
}
