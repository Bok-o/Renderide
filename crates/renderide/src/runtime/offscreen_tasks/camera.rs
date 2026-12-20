//! Host camera render-task queue, offscreen render, GPU readback, and IPC writeback.

use std::sync::Arc;

use hashbrown::HashSet;

use crate::backend::RenderBackend;
use crate::camera::{ViewId, camera_render_task_world_matrix, host_camera_frame_for_render_task};
use crate::gpu::driver_thread::{DriverWaitError, SubmitToken};
use crate::gpu::readback::{AwaitBufferMapError, await_buffer_map};
use crate::gpu::{FrameSubmitKind, GpuContext, GpuLimits, GpuRetainedResources};
use crate::ipc::SharedMemoryAccessor;
use crate::log_throttle::LogThrottle;
use crate::render_graph::{
    FrameViewClear, GraphExecuteError, OffscreenWriteTarget, RenderPathProfile, ViewPostProcessing,
};
use crate::scene::{RenderSpaceId, RenderSpaceRead, SceneCoordinator, SceneSpaceRead};
use crate::shared::{CameraRenderParameters, CameraRenderTask, RenderingContext, TextureFormat};
use crate::world_mesh::{
    CameraTransformDrawFilter, ViewLayerPolicy, ViewRenderSpaceScope,
    WorldMeshDrawCollectParallelism,
};

use super::super::RendererRuntime;
use super::super::frame::schedule::{
    CpuRenderSchedule, RenderScheduleKind, execute_one_shot_view_plans,
};
use super::super::frame::view_plan::{
    FrameViewPlan, FrameViewPlanParams, FrameViewPlanTarget, OffscreenTargetHandles,
};
use super::readback::{LinearTextureReadbackPlan, LinearTextureReadbackPlanError};

mod alpha_coverage;
mod camera360;
mod result_write;
#[cfg(test)]
mod tests;
mod texture_readback;

pub(in crate::runtime) use result_write::zero_camera_render_task_results;
use result_write::{output_byte_count, write_camera_task_result, zero_task_result};

static CAMERA_FAILURE_LOG: LogThrottle = LogThrottle::new();
/// Color attachment format used for CPU camera readback tasks.
const CAMERA_TASK_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// Bytes per texel copied from the readback color target.
pub(super) const RGBA8_BYTES_PER_PIXEL: usize = 4;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CameraTaskOutputFormat {
    Argb32,
    Rgba32,
    Bgra32,
    Rgb24,
}

impl CameraTaskOutputFormat {
    pub(super) fn from_texture_format(format: TextureFormat) -> Option<Self> {
        match format {
            TextureFormat::ARGB32 => Some(Self::Argb32),
            TextureFormat::RGBA32 => Some(Self::Rgba32),
            TextureFormat::BGRA32 => Some(Self::Bgra32),
            TextureFormat::RGB24 => Some(Self::Rgb24),
            _ => None,
        }
    }

    pub(super) const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Argb32 | Self::Rgba32 | Self::Bgra32 => 4,
            Self::Rgb24 => 3,
        }
    }

    pub(super) const fn needs_alpha_coverage_repair(self) -> bool {
        matches!(self, Self::Argb32 | Self::Rgba32 | Self::Bgra32)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct CameraTaskExtent {
    pub(super) width: u32,
    pub(super) height: u32,
}

impl CameraTaskExtent {
    fn from_parameters(parameters: &CameraRenderParameters) -> Result<Self, CameraReadbackError> {
        let width = u32::try_from(parameters.resolution.x).map_err(|_err| {
            CameraReadbackError::InvalidExtent {
                width: parameters.resolution.x,
                height: parameters.resolution.y,
            }
        })?;
        let height = u32::try_from(parameters.resolution.y).map_err(|_err| {
            CameraReadbackError::InvalidExtent {
                width: parameters.resolution.x,
                height: parameters.resolution.y,
            }
        })?;
        if width == 0 || height == 0 {
            return Err(CameraReadbackError::InvalidExtent {
                width: parameters.resolution.x,
                height: parameters.resolution.y,
            });
        }
        Ok(Self { width, height })
    }

    const fn tuple(self) -> (u32, u32) {
        (self.width, self.height)
    }
}

#[derive(Debug, thiserror::Error)]
pub(super) enum CameraReadbackError {
    #[error("CameraRenderTask missing parameters")]
    MissingParameters,
    #[error("CameraRenderTask render space {0} is missing")]
    MissingRenderSpace(i32),
    #[error("CameraRenderTask render space {0} is inactive")]
    InactiveRenderSpace(i32),
    #[error("CameraRenderTask extent {width}x{height} is invalid")]
    InvalidExtent { width: i32, height: i32 },
    #[error("CameraRenderTask extent {width}x{height} exceeds max_texture_dimension_2d={max}")]
    ExtentExceedsLimit { width: u32, height: u32, max: u32 },
    #[error("CameraRenderTask format {0:?} is not supported for readback")]
    UnsupportedFormat(TextureFormat),
    #[error(
        "CameraRenderTask Camera360 requires 6 texture array layers but max_texture_array_layers={max}"
    )]
    CubemapArrayLayersUnsupported { max: u32 },
    #[error("CameraRenderTask readback buffer {size} bytes exceeds device max_buffer_size={max}")]
    ReadbackBufferTooLarge { size: u64, max: u64 },
    #[error("CameraRenderTask output byte count overflow")]
    OutputByteCountOverflow,
    #[error(
        "CameraRenderTask result exceeds {max} bytes (required {required}, descriptor {actual})"
    )]
    ResultTooLarge {
        required: usize,
        actual: usize,
        max: usize,
    },
    #[error(transparent)]
    Budget(#[from] super::CaptureBudgetError),
    #[error("CameraRenderTask mapped readback is too small: need {required} bytes, got {actual}")]
    MappedReadbackTooSmall { required: usize, actual: usize },
    #[error(
        "CameraRenderTask result shared-memory descriptor is too small: need {required} bytes, got {actual}"
    )]
    ResultDescriptorTooSmall { required: usize, actual: usize },
    #[error("CameraRenderTask result shared-memory descriptor could not be mapped")]
    SharedMemoryMapFailed,
    #[error("CameraRenderTask render graph failed: {0}")]
    Graph(#[from] GraphExecuteError),
    #[error("GPU driver rejected camera readback submission")]
    SubmitRejected,
    #[error("CameraRenderTask readback skipped: {0}")]
    Driver(#[from] DriverWaitError),
    #[error("CameraRenderTask readback poll failed: {0}")]
    Poll(wgpu::PollError),
    #[error("CameraRenderTask map_async timed out")]
    ReadbackTimeout,
    #[error("CameraRenderTask map_async failed: {0}")]
    Map(String),
}

impl From<AwaitBufferMapError> for CameraReadbackError {
    fn from(err: AwaitBufferMapError) -> Self {
        match err {
            AwaitBufferMapError::Poll(error) => Self::Poll(error),
            AwaitBufferMapError::Timeout => Self::ReadbackTimeout,
            AwaitBufferMapError::Map(s) => Self::Map(s),
        }
    }
}

impl From<LinearTextureReadbackPlanError> for CameraReadbackError {
    fn from(err: LinearTextureReadbackPlanError) -> Self {
        match err {
            LinearTextureReadbackPlanError::InvalidExtent { width, height } => {
                Self::InvalidExtent {
                    width: i32::try_from(width).unwrap_or(i32::MAX),
                    height: i32::try_from(height).unwrap_or(i32::MAX),
                }
            }
            LinearTextureReadbackPlanError::InvalidBytesPerPixel
            | LinearTextureReadbackPlanError::OutputByteCountOverflow => {
                Self::OutputByteCountOverflow
            }
            LinearTextureReadbackPlanError::ReadbackBufferTooLarge { size, max } => {
                Self::ReadbackBufferTooLarge { size, max }
            }
            LinearTextureReadbackPlanError::MappedReadbackTooSmall { required, actual } => {
                Self::MappedReadbackTooSmall { required, actual }
            }
        }
    }
}

#[derive(Default)]
struct CameraReadbackDrainStats {
    completed: u64,
    failed: u64,
}

/// Validated output shared by flat captures and the Camera360 projection pass.
#[derive(Debug)]
struct CameraOutputPlan {
    extent: CameraTaskExtent,
    format: CameraTaskOutputFormat,
    allocation_bytes: u64,
}

fn plan_camera_output(
    parameters: &CameraRenderParameters,
    descriptor_length: i32,
    limits: &GpuLimits,
) -> Result<CameraOutputPlan, CameraReadbackError> {
    let format = CameraTaskOutputFormat::from_texture_format(parameters.texture_format).ok_or(
        CameraReadbackError::UnsupportedFormat(parameters.texture_format),
    )?;
    let extent = CameraTaskExtent::from_parameters(parameters)?;
    result_write::validate_camera_result(extent, format, descriptor_length)?;
    if !limits.texture_2d_fits(extent.width, extent.height) {
        return Err(CameraReadbackError::ExtentExceedsLimit {
            width: extent.width,
            height: extent.height,
            max: limits.max_texture_dimension_2d(),
        });
    }
    let readback = LinearTextureReadbackPlan::new(
        wgpu::Extent3d {
            width: extent.width,
            height: extent.height,
            depth_or_array_layers: 1,
        },
        RGBA8_BYTES_PER_PIXEL as u32,
        limits.max_buffer_size(),
    )?;
    // Output color and depth, a padded GPU readback and a tight CPU RGBA copy.
    // RGB24 results also use RGBA throughout rendering and readback.
    let pixels = u64::from(extent.width) * u64::from(extent.height);
    let allocation_bytes = pixels
        .saturating_mul(2 * RGBA8_BYTES_PER_PIXEL as u64 + super::DEPTH_STENCIL_BYTES_PER_TEXEL)
        .saturating_add(readback.buffer_size());
    super::CaptureBudget::standard(0).check(allocation_bytes)?;
    Ok(CameraOutputPlan {
        extent,
        format,
        allocation_bytes,
    })
}

struct CameraTaskTargets {
    color_texture: Arc<wgpu::Texture>,
    color_view: Arc<wgpu::TextureView>,
    depth_texture: Arc<wgpu::Texture>,
    depth_view: Arc<wgpu::TextureView>,
    color_format: wgpu::TextureFormat,
    extent: CameraTaskExtent,
}

impl CameraTaskTargets {
    fn create(gpu: &GpuContext, output: &CameraOutputPlan) -> Self {
        let extent = output.extent;
        let size = wgpu::Extent3d {
            width: extent.width,
            height: extent.height,
            depth_or_array_layers: 1,
        };
        let color_texture = Arc::new(gpu.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("renderide-camera-task-color"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: CAMERA_TASK_COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        }));
        let color_view =
            Arc::new(color_texture.create_view(&wgpu::TextureViewDescriptor::default()));
        crate::profiling::note_resource_churn!(TextureView, "runtime::camera_task_color_view");

        let depth_texture = Arc::new(gpu.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("renderide-camera-task-depth"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: crate::gpu::main_forward_depth_stencil_format(gpu.device().features()),
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        }));
        let depth_view =
            Arc::new(depth_texture.create_view(&wgpu::TextureViewDescriptor::default()));
        crate::profiling::note_resource_churn!(TextureView, "runtime::camera_task_depth_view");

        Self {
            color_texture,
            color_view,
            depth_texture,
            depth_view,
            color_format: CAMERA_TASK_COLOR_FORMAT,
            extent,
        }
    }

    fn to_offscreen_handles(&self) -> OffscreenTargetHandles {
        OffscreenTargetHandles::new(
            OffscreenWriteTarget::Untracked,
            self.color_texture.as_ref().clone(),
            self.color_view.as_ref().clone(),
            self.depth_texture.as_ref().clone(),
            self.depth_view.as_ref().clone(),
            self.extent.tuple(),
            self.color_format,
        )
    }
}

impl RendererRuntime {
    /// Appends host camera render tasks to the pre-begin-frame GPU readback queue.
    pub(in crate::runtime) fn queue_camera_render_tasks(&mut self, tasks: &[CameraRenderTask]) {
        profiling::scope!("camera_task::queue");
        if tasks.is_empty() {
            return;
        }
        self.tick_state
            .submit_completion_work
            .queue_camera_tasks(tasks);
        self.set_pending_camera_readbacks(self.tick_state.submit_completion_work.camera_count());
    }

    /// Drains queued camera readback tasks before the next host begin-frame is sent.
    pub fn drain_camera_render_tasks(&mut self, gpu: &mut GpuContext) {
        profiling::scope!("camera_task::drain");
        let tasks = self.tick_state.submit_completion_work.take_camera_tasks();
        if tasks.is_empty() {
            self.set_pending_camera_readbacks(0);
            return;
        }
        self.sync_master_msaa(gpu);
        self.set_pending_camera_readbacks(tasks.len());
        let frame_time_seconds = self.tick_state.frame_time_seconds();
        let mut stats = CameraReadbackDrainStats::default();
        let RendererRuntime {
            frontend,
            backend,
            scene,
            host_camera,
            diagnostics,
            ..
        } = self;
        let Some(shm) = frontend.shared_memory_mut() else {
            logger::warn!(
                "dropping {} CameraRenderTask readback(s): shared memory is unavailable",
                tasks.len()
            );
            stats.failed = tasks.len() as u64;
            diagnostics.set_pending_camera_readbacks(0);
            diagnostics.note_camera_readback_results(stats.completed, stats.failed);
            return;
        };

        let base_camera = &*host_camera;
        let total = tasks.len();
        for (index, task) in tasks.into_iter().enumerate() {
            let task_index = i32::try_from(index).unwrap_or(i32::MAX);
            match render_camera_task(CameraTaskRenderCtx {
                gpu: &mut *gpu,
                backend: &mut *backend,
                scene,
                base_camera,
                shm: &mut *shm,
                task_index,
                task: &task,
                frame_time_seconds,
            }) {
                Ok(()) => stats.completed = stats.completed.saturating_add(1),
                Err(error) => {
                    stats.failed = stats.failed.saturating_add(1);
                    if let Some(occurrence) = CAMERA_FAILURE_LOG.should_log(4, 128) {
                        logger::warn!(
                            "CameraRenderTask readback failed for render_space_id={} task_index={task_index}: {error} occurrence={occurrence}",
                            task.render_space_id
                        );
                    }
                    zero_task_result(shm, &task.result_data);
                }
            }
            let remaining = total.saturating_sub(index.saturating_add(1));
            diagnostics.set_pending_camera_readbacks(remaining);
        }
        diagnostics.set_pending_camera_readbacks(0);
        diagnostics.note_camera_readback_results(stats.completed, stats.failed);
    }
}

struct CameraTaskRenderCtx<'a> {
    gpu: &'a mut GpuContext,
    backend: &'a mut RenderBackend,
    scene: &'a SceneCoordinator,
    base_camera: &'a crate::camera::HostCameraFrame,
    shm: &'a mut SharedMemoryAccessor,
    task_index: i32,
    task: &'a CameraRenderTask,
    frame_time_seconds: f32,
}

fn render_camera_task(ctx: CameraTaskRenderCtx<'_>) -> Result<(), CameraReadbackError> {
    profiling::scope!("camera_task::render_one");
    if ctx
        .task
        .parameters
        .as_ref()
        .is_some_and(camera360::camera_render_parameters_request_camera360)
    {
        return camera360::render_camera360_task(ctx);
    }
    let planned = plan_camera_task(
        ctx.gpu,
        ctx.scene,
        ctx.base_camera,
        ctx.task_index,
        ctx.task,
        ctx.frame_time_seconds,
    )?;
    render_camera_task_offscreen(ctx.gpu, ctx.backend, ctx.scene, planned.plan)?;
    let mut commands = CameraReadbackCommands::new(ctx.gpu);
    if planned.output_format.needs_alpha_coverage_repair() {
        alpha_coverage::apply_camera_task_alpha_coverage(ctx.gpu, &mut commands, &planned.targets);
    }
    let rgba = readback_camera_task_texture(ctx.gpu, commands, &planned.targets)?;
    write_camera_task_result(
        ctx.shm,
        ctx.task,
        planned.output_format,
        planned.targets.extent,
        &rgba,
    )
}

struct PlannedCameraTask {
    plan: FrameViewPlan<'static>,
    targets: CameraTaskTargets,
    output_format: CameraTaskOutputFormat,
}

fn active_camera_task_space<S>(scene: &S, render_space_id: i32) -> Result<(), CameraReadbackError>
where
    S: SceneSpaceRead + ?Sized,
{
    let id = RenderSpaceId(render_space_id);
    let Some(space) = scene.space(id) else {
        return Err(CameraReadbackError::MissingRenderSpace(render_space_id));
    };
    if !RenderSpaceRead::is_active(space) {
        return Err(CameraReadbackError::InactiveRenderSpace(render_space_id));
    }
    Ok(())
}

fn plan_camera_task<S>(
    gpu: &GpuContext,
    scene: &S,
    base_camera: &crate::camera::HostCameraFrame,
    task_index: i32,
    task: &CameraRenderTask,
    frame_time_seconds: f32,
) -> Result<PlannedCameraTask, CameraReadbackError>
where
    S: SceneSpaceRead + ?Sized,
{
    profiling::scope!("camera_task::plan");
    let parameters = task
        .parameters
        .as_ref()
        .ok_or(CameraReadbackError::MissingParameters)?;
    let output = plan_camera_output(parameters, task.result_data.length, gpu.limits())?;
    let extent = output.extent;
    let render_space_id = RenderSpaceId(task.render_space_id);
    active_camera_task_space(scene, task.render_space_id)?;
    let targets = CameraTaskTargets::create(gpu, &output);
    let camera_world_matrix = camera_render_task_world_matrix(task.position, task.rotation);
    let host_camera = host_camera_frame_for_render_task(
        base_camera,
        parameters,
        extent.tuple(),
        camera_world_matrix,
    );
    let filter = draw_filter_from_camera_render_task(task);
    let mut plan = FrameViewPlan::new(
        &host_camera,
        FrameViewPlanParams {
            render_context: RenderingContext::RenderToAsset,
            frame_time_seconds,
            view_id: ViewId::camera_render_task(render_space_id, task_index),
            viewport_px: extent.tuple(),
            clear: FrameViewClear::from_camera_render_parameters(parameters),
            profile: RenderPathProfile::camera_readback(camera_render_task_post_processing(
                parameters,
            )),
            target: FrameViewPlanTarget::offscreen(targets.to_offscreen_handles()),
        },
    );
    plan.draw_filter = Some(filter);
    plan.transform_filter_space = Some(render_space_id);
    plan.render_space_scope = camera_render_task_scope(task, render_space_id);
    plan.layer_policy = camera_render_task_layer_policy(parameters);
    Ok(PlannedCameraTask {
        plan,
        targets,
        output_format: output.format,
    })
}

fn camera_render_task_post_processing(parameters: &CameraRenderParameters) -> ViewPostProcessing {
    ViewPostProcessing::from_camera_render_parameters(parameters)
}

fn camera_render_task_layer_policy(parameters: &CameraRenderParameters) -> ViewLayerPolicy {
    ViewLayerPolicy::camera(parameters.render_private_ui)
}

fn camera_render_task_scope(
    task: &CameraRenderTask,
    render_space_id: RenderSpaceId,
) -> ViewRenderSpaceScope {
    if task.only_render_list.is_empty() {
        ViewRenderSpaceScope::AllActive
    } else {
        ViewRenderSpaceScope::single(render_space_id)
    }
}

fn draw_filter_from_camera_render_task(task: &CameraRenderTask) -> CameraTransformDrawFilter {
    if task.only_render_list.is_empty() {
        CameraTransformDrawFilter {
            only: None,
            exclude: task.exclude_render_list.iter().copied().collect(),
        }
    } else {
        CameraTransformDrawFilter {
            only: Some(
                task.only_render_list
                    .iter()
                    .copied()
                    .collect::<HashSet<_>>(),
            ),
            exclude: task.exclude_render_list.iter().copied().collect(),
        }
    }
}

fn render_camera_task_offscreen(
    gpu: &mut GpuContext,
    backend: &mut RenderBackend,
    scene: &SceneCoordinator,
    plan: FrameViewPlan<'static>,
) -> Result<(), CameraReadbackError> {
    profiling::scope!("camera_task::offscreen_render");
    execute_one_shot_view_plans(
        CpuRenderSchedule::new(RenderScheduleKind::CameraTask),
        gpu,
        backend,
        scene,
        vec![plan],
        WorldMeshDrawCollectParallelism::Full,
    )
    .map_err(CameraReadbackError::Graph)
}

/// Dependent passes and the final copy share a single driver submission behind the graph.
struct CameraReadbackCommands {
    encoder: wgpu::CommandEncoder,
    retained: GpuRetainedResources,
}

impl CameraReadbackCommands {
    fn new(gpu: &GpuContext) -> Self {
        Self {
            encoder: gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("renderide-camera-task-readback"),
                }),
            retained: GpuRetainedResources::new(),
        }
    }
}

fn readback_camera_task_texture(
    gpu: &mut GpuContext,
    commands: CameraReadbackCommands,
    targets: &CameraTaskTargets,
) -> Result<Vec<u8>, CameraReadbackError> {
    readback_texture(
        gpu,
        commands,
        &targets.color_texture,
        RGBA8_BYTES_PER_PIXEL as u32,
    )
}

fn readback_texture(
    gpu: &mut GpuContext,
    mut commands: CameraReadbackCommands,
    color_texture: &wgpu::Texture,
    bytes_per_pixel: u32,
) -> Result<Vec<u8>, CameraReadbackError> {
    profiling::scope!("camera_task::gpu_copy_and_map");
    let plan = LinearTextureReadbackPlan::new(
        color_texture.size(),
        bytes_per_pixel,
        gpu.limits().max_buffer_size(),
    )?;
    let readback = create_readback_buffer(gpu, plan);
    encode_texture_to_buffer_copy(gpu, &mut commands.encoder, color_texture, plan, &readback);
    let command_buffer = {
        profiling::scope!("CommandEncoder::finish::camera_task_readback");
        commands.encoder.finish()
    };
    // The worker can still own this batch if the bounded flush times out.
    commands.retained.retain_texture(color_texture.clone());
    commands.retained.retain_buffer(readback.clone());
    let token = gpu.submit_frame_batch_with_retained_resources(
        FrameSubmitKind::BackgroundGpuWork,
        vec![command_buffer],
        None,
        None,
        Vec::new(),
        commands.retained,
    );
    await_readback_submit(
        token,
        |token| gpu.is_submit_done(token),
        || gpu.flush_driver(),
    )?;
    let slice = readback.slice(..);
    {
        profiling::scope!("camera_task::map_readback");
        await_buffer_map(slice, gpu.device())?;
    }
    let tight = {
        profiling::scope!("camera_task::copy_padded_rows");
        let view = slice
            .get_mapped_range()
            .map_err(|err| CameraReadbackError::Map(err.to_string()))?;
        plan.copy_mapped_rows_to_tight(&view)?
    };
    readback.unmap();
    Ok(tight)
}

/// Mapping must start after the copy reaches Queue::submit. The map then waits for GPU completion.
fn await_readback_submit(
    token: Option<SubmitToken>,
    is_done: impl Fn(SubmitToken) -> bool,
    flush: impl FnOnce() -> Result<(), DriverWaitError>,
) -> Result<(), CameraReadbackError> {
    let token = token.ok_or(CameraReadbackError::SubmitRejected)?;
    if !is_done(token) {
        flush()?;
        if !is_done(token) {
            return Err(DriverWaitError::NotReady.into());
        }
    }
    Ok(())
}

fn create_readback_buffer(gpu: &GpuContext, plan: LinearTextureReadbackPlan) -> wgpu::Buffer {
    let buffer = gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("renderide-camera-task-readback"),
        size: plan.buffer_size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    crate::profiling::note_resource_churn!(Buffer, "runtime::camera_task_readback_buffer");
    buffer
}

fn encode_texture_to_buffer_copy(
    gpu: &mut GpuContext,
    encoder: &mut wgpu::CommandEncoder,
    color_texture: &wgpu::Texture,
    plan: LinearTextureReadbackPlan,
    readback: &wgpu::Buffer,
) {
    profiling::scope!("camera_task::gpu_copy");
    let copy_query = gpu
        .gpu_profiler_mut()
        .map(|p| p.begin_query("camera_task::texture_to_buffer_copy", encoder));
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: color_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: readback,
            layout: plan.copy_buffer_layout(),
        },
        plan.copy_extent(),
    );
    if let Some(query) = copy_query
        && let Some(prof) = gpu.gpu_profiler_mut()
    {
        prof.end_query(encoder, query);
        prof.resolve_queries(encoder);
    }
}
