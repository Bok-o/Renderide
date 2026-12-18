//! Standalone GGX convolver for caller-owned cubemap textures.

use std::sync::Arc;

use crate::assets::texture::estimate_gpu_cubemap_bytes;
use crate::profiling::GpuProfilerHandle;

use super::encode::{
    ConvolveEncodeContext, DownsampleEncodeContext, StitchEncodeContext, encode_convolve_mips,
    encode_downsample_mips, encode_stitch_mip,
};
use super::errors::SkyboxIblConvolveError;
use super::key::{mip_extent, source_max_lod};
use super::pipeline_store::{PipelineSlot, PipelineStore};
use super::resources::{
    IBL_CUBE_FORMAT, PendingBakeResources, create_full_array_sample_view, create_ibl_cube,
};

/// Resources produced while encoding convolve passes and retained until submit completion.
pub(crate) struct SkyboxIblConvolveResources {
    _resources: PendingBakeResources,
    _sampler: Arc<wgpu::Sampler>,
}

/// Texture set used while convolving a caller-owned cubemap.
struct ConvolverTextures {
    /// Stitched source radiance mip pyramid.
    source_cube: super::resources::IblCubeTexture,
    /// One six-face level shared by all downsample and filter passes.
    scratch_cube: super::resources::IblCubeTexture,
    /// Full-mip 2D-array view of [`Self::source_cube`].
    source_sample_view: Arc<wgpu::TextureView>,
}

impl ConvolverTextures {
    /// Allocates the transient textures and sample view for one cube size.
    fn create(device: &wgpu::Device, face_size: u32, mip_levels: u32) -> Self {
        let source_cube = create_ibl_cube(
            device,
            "skybox_ibl_existing_source_cube",
            face_size,
            mip_levels,
        );
        let scratch_cube = create_ibl_cube(
            device,
            "skybox_ibl_existing_scratch_cube",
            mip_extent(face_size, 1),
            1,
        );
        let source_sample_view = Arc::new(create_full_array_sample_view(
            source_cube.texture.as_ref(),
            mip_levels,
        ));
        Self {
            source_cube,
            scratch_cube,
            source_sample_view,
        }
    }

    /// Retains transient textures and views until the caller's submit completes.
    fn retain_transient(&self, resources: &mut PendingBakeResources) {
        resources.textures.push(self.source_cube.texture.clone());
        resources.textures.push(self.scratch_cube.texture.clone());
        resources.source_sample_view = Some(self.source_sample_view.clone());
    }
}

/// Minimal GGX convolver for caller-owned cubemap textures.
#[derive(Default)]
pub(crate) struct SkyboxIblConvolver {
    pipelines: PipelineStore,
    /// One working set for successive, serial readbacks in the current task drain.
    textures: Option<ConvolverTextures>,
}

impl SkyboxIblConvolver {
    /// Creates an empty convolver with lazily-built GPU resources.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Mip zero is stitched directly. The largest unstitched output is mip one.
    pub(crate) fn scratch_bytes(face_size: u32, mip_levels: u32) -> u64 {
        estimate_gpu_cubemap_bytes(IBL_CUBE_FORMAT, face_size, mip_levels).saturating_add(
            estimate_gpu_cubemap_bytes(IBL_CUBE_FORMAT, mip_extent(face_size, 1), 1),
        )
    }

    /// Encodes GGX convolve passes for mips `1..mip_levels` of `texture`.
    pub(crate) fn encode_existing_cube_mips(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        face_size: u32,
        mip_levels: u32,
        profiler: Option<&GpuProfilerHandle>,
    ) -> Result<SkyboxIblConvolveResources, SkyboxIblConvolveError> {
        profiling::scope!("skybox_ibl::encode_existing_cube_mips");
        let sampler = self.pipelines.ensure_sampler(device);
        self.pipelines
            .ensure(PipelineSlot::Convolve, device)
            .map_err(|_err| SkyboxIblConvolveError::MissingShader("skybox_ibl_convolve_params"))?;
        self.pipelines
            .ensure(PipelineSlot::Downsample, device)
            .map_err(|_err| SkyboxIblConvolveError::MissingShader("skybox_ibl_downsample"))?;
        self.pipelines
            .ensure(PipelineSlot::Stitch, device)
            .map_err(|_err| SkyboxIblConvolveError::MissingShader("skybox_ibl_stitch"))?;
        let convolve_pipeline = self
            .pipelines
            .get(PipelineSlot::Convolve)
            .map_err(|_err| SkyboxIblConvolveError::MissingShader("skybox_ibl_convolve_params"))?;
        let downsample_pipeline = self
            .pipelines
            .get(PipelineSlot::Downsample)
            .map_err(|_err| SkyboxIblConvolveError::MissingShader("skybox_ibl_downsample"))?;
        let stitch_pipeline = self
            .pipelines
            .get(PipelineSlot::Stitch)
            .map_err(|_err| SkyboxIblConvolveError::MissingShader("skybox_ibl_stitch"))?;

        // The caller submits and maps each bake before encoding the next. Drop a
        // mismatched set before allocating so different sizes cannot accumulate.
        if self.textures.as_ref().is_some_and(|set| {
            set.source_cube.texture.width() != face_size
                || set.source_cube.texture.mip_level_count() != mip_levels
        }) {
            self.textures = None;
        }
        let textures = self
            .textures
            .get_or_insert_with(|| ConvolverTextures::create(device, face_size, mip_levels));
        let mut resources = PendingBakeResources::default();
        textures.retain_transient(&mut resources);
        encode_stitch_mip(
            StitchEncodeContext {
                device,
                encoder,
                pipeline: stitch_pipeline,
                src_texture: texture,
                dst_texture: textures.source_cube.texture.as_ref(),
                dst_mip: 0,
                dst_size: face_size,
                profiler,
                label: "skybox_ibl stitch existing source mip0",
                profiler_label: "skybox_ibl::stitch_existing_source_mip0".to_string(),
            },
            &mut resources,
        );
        encode_stitch_mip(
            StitchEncodeContext {
                device,
                encoder,
                pipeline: stitch_pipeline,
                src_texture: textures.source_cube.texture.as_ref(),
                dst_texture: texture,
                dst_mip: 0,
                dst_size: face_size,
                profiler,
                label: "skybox_ibl stitch existing output mip0",
                profiler_label: "skybox_ibl::stitch_existing_output_mip0".to_string(),
            },
            &mut resources,
        );
        encode_downsample_mips(
            DownsampleEncodeContext {
                device,
                encoder,
                pipeline: downsample_pipeline,
                stitch_pipeline,
                texture: textures.source_cube.texture.as_ref(),
                scratch_texture: textures.scratch_cube.texture.as_ref(),
                face_size,
                mip_levels,
                profiler,
            },
            &mut resources,
        );
        encode_convolve_mips(
            ConvolveEncodeContext {
                device,
                encoder,
                pipeline: convolve_pipeline,
                stitch_pipeline,
                texture,
                scratch_texture: textures.scratch_cube.texture.as_ref(),
                src_view: textures.source_sample_view.as_ref(),
                sampler: sampler.as_ref(),
                face_size,
                mip_levels,
                src_max_lod: source_max_lod(mip_levels),
                profiler,
            },
            &mut resources,
        );
        Ok(SkyboxIblConvolveResources {
            _resources: resources,
            _sampler: sampler,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skybox::ibl_cache::mip_levels_for_edge;

    #[test]
    fn convolver_reuses_one_scratch_level_for_all_faces_and_mips() {
        let (device, queue) = wgpu::Device::noop(&Default::default());
        let mut convolver = SkyboxIblConvolver::new();
        for edge in [1, 33, 64] {
            let mips = mip_levels_for_edge(edge);
            let cube = create_ibl_cube(&device, "test_probe", edge, mips);
            let mut previous = None;
            for _ in 0..2 {
                let mut encoder = device.create_command_encoder(&Default::default());
                let _resources = convolver
                    .encode_existing_cube_mips(
                        &device,
                        &mut encoder,
                        &cube.texture,
                        edge,
                        mips,
                        None,
                    )
                    .unwrap();
                queue.submit([encoder.finish()]);
                let set = convolver.textures.as_ref().unwrap();
                let scratch = &set.scratch_cube.texture;
                assert_eq!(scratch.width(), (edge / 2).max(1));
                assert_eq!(scratch.depth_or_array_layers(), 6);
                assert_eq!(scratch.mip_level_count(), 1);
                if let Some(previous) = previous.replace(Arc::clone(scratch)) {
                    assert!(Arc::ptr_eq(&previous, scratch));
                }
            }
        }
    }
}
