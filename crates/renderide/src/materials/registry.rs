//! [`MaterialRegistry`]: [`MaterialRouter`], [`super::MaterialPipelineCache`], and shader route updates.

use std::sync::Arc;

use hashbrown::HashSet;
use parking_lot::Mutex;

use super::asset_graph::MaterialAssetGraph;
use super::cache::{
    MaterialPipelineCache, MaterialPipelineCacheDiagnosticSnapshot, MaterialPipelineLookup,
    MaterialPipelineSet, MaterialPipelineVariantSpec,
};
use super::pipeline_kind::RasterPipelineKind;
use super::raster_pipeline::MaterialPipelineDesc;
use super::router::MaterialRouter;
use super::{
    GlobalUniformValueType, MaterialShaderGraphDiagnosticSnapshot, MaterialShaderHotReloadReport,
};

/// Pipeline set paired with the concrete raster kind that produced it.
#[derive(Clone)]
pub(crate) struct MaterialPipelineResolution {
    /// Raster pipeline kind whose layout matches [`Self::pipelines`].
    pub(crate) kind: RasterPipelineKind,
    /// Pipeline set for the resolved raster kind.
    pub(crate) pipelines: MaterialPipelineSet,
}

impl MaterialPipelineResolution {
    /// Builds a resolved pipeline value from a concrete kind and ready pipeline set.
    fn new(kind: RasterPipelineKind, pipelines: MaterialPipelineSet) -> Self {
        Self { kind, pipelines }
    }
}

/// Full cache lookup request for one material pipeline variant.
struct PipelineLookupRequest<'a> {
    /// Host shader asset id for diagnostics, or [`None`] for direct-kind lookups.
    shader_asset_id: Option<i32>,
    /// Raster pipeline kind to resolve.
    kind: &'a RasterPipelineKind,
    /// Attachment formats and sample count.
    desc: &'a MaterialPipelineDesc,
    /// Material-driven pipeline-state selectors (permutation, blend, render state, front face,
    /// primitive topology).
    variant: MaterialPipelineVariantSpec,
}

/// Owning table of material routing and pipeline cache.
pub struct MaterialRegistry {
    /// Shader/material graph state for routes, source generations, and dependency hooks.
    asset_graph: MaterialAssetGraph,
    cache: MaterialPipelineCache,
    warned: Mutex<HashSet<u64>>,
    /// Only headless captures need to know which draws missed a pipeline. Recording
    /// workers share this set, but speculative warmups never contribute to it.
    pending_draws: Option<Mutex<HashSet<RasterPipelineKind>>>,
}

impl MaterialRegistry {
    fn try_pipeline_with_fallback(
        &self,
        request: PipelineLookupRequest<'_>,
    ) -> Option<MaterialPipelineResolution> {
        let PipelineLookupRequest {
            shader_asset_id,
            kind,
            desc,
            variant,
        } = request;
        let source = self
            .asset_graph
            .shader_source_snapshot(kind, variant.permutation);
        let lookup = self.cache.get_or_queue(
            kind,
            desc,
            variant,
            source.generation,
            source.source_override,
        );
        let reason = match lookup {
            MaterialPipelineLookup::Ready(p) if !p.is_empty() => {
                return Some(MaterialPipelineResolution::new(kind.clone(), p));
            }
            MaterialPipelineLookup::Ready(_) => "empty pipeline set",
            MaterialPipelineLookup::Pending => {
                // Record the requested kind even if the recursive Null lookup succeeds.
                // Diagnostic deduplication must not hide misses on subsequent frames.
                if let Some(pending) = &self.pending_draws {
                    pending.lock().insert(kind.clone());
                }
                "pipeline build pending"
            }
            MaterialPipelineLookup::Failed(ref err) => err.as_ref(),
        };
        let fallback = match kind {
            RasterPipelineKind::Null => None,
            RasterPipelineKind::EmbeddedStem(_) => self.null_pipeline_for_variant(desc, variant),
        };
        let key = self
            .cache
            .warning_key(kind, desc, variant, source.generation, &lookup);
        if self.warned.lock().insert(key) {
            let action = if fallback.is_some() {
                "using Null fallback"
            } else {
                "skipping batch"
            };
            // Pending pipelines are routine at startup in both modes.
            if matches!(lookup, MaterialPipelineLookup::Pending) {
                logger::debug!(
                    "Material pipeline {kind:?} (shader_asset_id={shader_asset_id:?}, \
                     generation={}, format={:?}, samples={}): {action} because {reason}",
                    source.generation,
                    desc.surface_format,
                    desc.sample_count,
                );
            } else {
                logger::warn!(
                    "Material pipeline {kind:?} (shader_asset_id={shader_asset_id:?}, \
                     generation={}, format={:?}, samples={}): {action} because {reason}",
                    source.generation,
                    desc.surface_format,
                    desc.sample_count,
                );
            }
        }
        fallback
    }

    /// Resolves the Null fallback pipeline for a caller that must abandon a routed embedded draw.
    pub(crate) fn null_pipeline_for_variant(
        &self,
        desc: &MaterialPipelineDesc,
        variant: MaterialPipelineVariantSpec,
    ) -> Option<MaterialPipelineResolution> {
        self.try_pipeline_with_fallback(PipelineLookupRequest {
            shader_asset_id: None,
            kind: &RasterPipelineKind::Null,
            desc,
            variant,
        })
    }

    /// Builds a registry whose router falls back to [`RasterPipelineKind::Null`] for unknown shader assets.
    pub fn with_default_families(
        device: Arc<wgpu::Device>,
        limits: Arc<crate::gpu::GpuLimits>,
        headless: bool,
    ) -> Self {
        let mut asset_graph = MaterialAssetGraph::new(RasterPipelineKind::Null);
        asset_graph.register_global_uniform("Renderide_FrameIndex", GlobalUniformValueType::Uint);
        asset_graph
            .register_global_uniform("Renderide_FrameTimeSeconds", GlobalUniformValueType::Float);
        asset_graph.register_global_uniform("Renderide_ViewPosition", GlobalUniformValueType::Vec4);
        asset_graph
            .register_global_uniform("Renderide_ViewProjection", GlobalUniformValueType::Mat4);
        Self {
            asset_graph,
            cache: MaterialPipelineCache::new(device, limits),
            warned: Mutex::default(),
            pending_draws: headless.then(Mutex::default),
        }
    }

    /// Returns the shader router used by draw preparation.
    pub(crate) fn router(&self) -> &MaterialRouter {
        self.asset_graph.router()
    }

    /// Inserts a host shader id -> pipeline mapping and optional resolved AssetBundle shader asset name.
    pub fn map_shader_route(
        &mut self,
        shader_asset_id: i32,
        pipeline: RasterPipelineKind,
        shader_asset_name: Option<String>,
        shader_variant_bits: Option<u32>,
    ) {
        self.asset_graph.register_shader_route(
            shader_asset_id,
            pipeline,
            shader_asset_name,
            shader_variant_bits,
        );
    }

    /// Removes routing for a host shader id [`crate::shared::ShaderUnload`].
    pub fn unmap_shader(&mut self, shader_asset_id: i32) {
        self.asset_graph.unregister_shader_route(shader_asset_id);
    }

    /// Resolves a cached or new pipeline for an already-resolved raster pipeline kind.
    pub(crate) fn pipeline_for_resolved_kind(
        &self,
        shader_asset_id: i32,
        kind: &RasterPipelineKind,
        desc: &MaterialPipelineDesc,
        variant: MaterialPipelineVariantSpec,
    ) -> Option<MaterialPipelineResolution> {
        self.try_pipeline_with_fallback(PipelineLookupRequest {
            shader_asset_id: Some(shader_asset_id),
            kind,
            desc,
            variant,
        })
    }

    /// Queues a background build without marking the pipeline as needed for capture.
    pub(crate) fn queue_pipeline_warmup(
        &self,
        kind: &RasterPipelineKind,
        desc: &MaterialPipelineDesc,
        variant: MaterialPipelineVariantSpec,
    ) {
        let source = self
            .asset_graph
            .shader_source_snapshot(kind, variant.permutation);
        self.cache.queue_warmup(
            kind,
            desc,
            variant,
            source.generation,
            source.source_override,
        );
    }

    /// Shader routes for the debug HUD (`shader_asset_id`, [`RasterPipelineKind`], optional AssetBundle shader metadata), sorted.
    pub fn shader_routes_for_hud(
        &self,
    ) -> Vec<(i32, RasterPipelineKind, Option<String>, Option<u32>)> {
        self.asset_graph.shader_routes_for_hud()
    }

    /// Resolved composed WGSL stem for a host shader id, when [`Self::map_shader_route`] recorded one.
    pub fn stem_for_shader_asset(&self, shader_asset_id: i32) -> Option<&str> {
        self.asset_graph.stem_for_shader_asset(shader_asset_id)
    }

    /// Froox shader variant bitmask for a host shader id, when one was parsed.
    pub fn variant_bits_for_shader_asset(&self, shader_asset_id: i32) -> Option<u32> {
        self.asset_graph
            .variant_bits_for_shader_asset(shader_asset_id)
    }

    /// Whether this registry serves offscreen headless captures.
    pub(crate) fn is_headless(&self) -> bool {
        self.pending_draws.is_some()
    }

    /// Allows headless retries to sleep between worker completions without waiting on a worker.
    pub(crate) fn has_pipeline_build_completions(&self) -> bool {
        self.cache.has_pipeline_build_completions()
    }

    /// Begin a render submission with a fresh set of draw misses. In particular,
    /// one-shot camera work earlier in the tick must not delay the main PNG.
    pub fn drain_pipeline_build_completions(&self) {
        if let Some(pending) = &self.pending_draws {
            pending.lock().clear();
        }
        self.cache.drain_pipeline_build_completions();
    }

    /// Takes the pending kinds observed by actual draws in the just-recorded submission.
    pub(crate) fn take_pending_draw_pipelines(&self) -> HashSet<RasterPipelineKind> {
        self.pending_draws
            .as_ref()
            .map(|pending| std::mem::take(&mut *pending.lock()))
            .unwrap_or_default()
    }

    /// Enables or disables development WGSL hot reload polling.
    pub(crate) fn set_dev_shader_hot_reload_enabled(&mut self, enabled: bool) {
        self.asset_graph.set_dev_hot_reload_enabled(enabled);
    }

    /// Polls local WGSL targets for development reload changes.
    pub(crate) fn poll_dev_shader_hot_reload(&mut self) -> MaterialShaderHotReloadReport {
        self.asset_graph.poll_dev_hot_reload()
    }

    /// Captures graph diagnostics.
    pub(crate) fn shader_graph_diagnostics(&self) -> MaterialShaderGraphDiagnosticSnapshot {
        self.asset_graph.diagnostic_snapshot()
    }

    /// Captures pipeline cache diagnostics.
    pub(crate) fn pipeline_cache_diagnostics(&self) -> MaterialPipelineCacheDiagnosticSnapshot {
        self.cache.diagnostic_snapshot()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::materials::{
        MaterialBlendMode, MaterialDepthOffsetState, MaterialPassRouting,
        MaterialShaderSpecializationKey,
    };

    fn setup_with_device(
        desc: &wgpu::DeviceDescriptor<'_>,
        headless: bool,
    ) -> (
        MaterialRegistry,
        MaterialPipelineDesc,
        MaterialPipelineVariantSpec,
    ) {
        let (device, _queue) = wgpu::Device::noop(desc);
        // Like the renderer, let uncaptured errors return an invalid handle instead of panicking.
        device.on_uncaptured_error(Arc::new(|error| {
            logger::error!("uncaptured wgpu error: {error}");
        }));
        let limits = crate::gpu::GpuLimits::synthetic_for_tests(
            device.limits(),
            device.features(),
            Default::default(),
        );
        let registry =
            MaterialRegistry::with_default_families(Arc::new(device), Arc::new(limits), headless);
        let desc = MaterialPipelineDesc {
            surface_format: wgpu::TextureFormat::Rgba16Float,
            depth_stencil_format: Some(wgpu::TextureFormat::Depth32Float),
            sample_count: 1,
            multiview_mask: None,
        };
        let variant = MaterialPipelineVariantSpec {
            permutation: Default::default(),
            shader_specialization: MaterialShaderSpecializationKey::disabled(),
            blend_mode: MaterialBlendMode::Opaque,
            render_state: Default::default(),
            pass_routing: Default::default(),
            front_face: Default::default(),
            primitive_topology: Default::default(),
        };
        (registry, desc, variant)
    }

    fn setup() -> (
        MaterialRegistry,
        MaterialPipelineDesc,
        MaterialPipelineVariantSpec,
    ) {
        setup_with_device(&wgpu::DeviceDescriptor::default(), false)
    }

    #[test]
    fn headless_pbs_retries_cold_draws_with_macos_metal_limits() {
        // wgpu-hal 29 Metal (macOS) and the Apple Paravirtual CI adapter. Keep
        // unrelated limits conservative and validate the actual packaged shader.
        let device = wgpu::DeviceDescriptor {
            required_limits: wgpu::Limits {
                max_bind_groups: 8,
                max_storage_buffers_per_shader_stage: 31,
                max_uniform_buffers_per_shader_stage: 31,
                max_sampled_textures_per_shader_stage: 128,
                max_samplers_per_shader_stage: 16,
                ..wgpu::Limits::downlevel_defaults()
            },
            required_features: wgpu::Features::DEPTH32FLOAT_STENCIL8,
            ..Default::default()
        };
        let (registry, mut desc, variant) = setup_with_device(&device, true);
        desc.depth_stencil_format = Some(wgpu::TextureFormat::Depth32FloatStencil8);
        let kind = RasterPipelineKind::EmbeddedStem(Arc::from("pbsmetallic_default"));
        // Frame order is significant. No worker result is visible until a later drain.
        registry.drain_pipeline_build_completions();
        registry.queue_pipeline_warmup(&kind, &desc, variant);
        assert!(registry.take_pending_draw_pipelines().is_empty());
        std::thread::scope(|scope| {
            for shader_id in 220..224 {
                let registry = &registry;
                let kind = &kind;
                scope.spawn(move || {
                    assert!(
                        registry
                            .pipeline_for_resolved_kind(shader_id, kind, &desc, variant)
                            .is_none()
                    );
                });
            }
        });
        assert_eq!(
            registry.take_pending_draw_pipelines(),
            HashSet::from([kind.clone(), RasterPipelineKind::Null])
        );
        assert_eq!(registry.pipeline_cache_diagnostics().pending_entries, 2);
        registry.cache.finish_one_build_for_tests();
        registry.cache.finish_one_build_for_tests();
        for shader_id in 220..224 {
            let resolved = registry
                .pipeline_for_resolved_kind(shader_id, &kind, &desc, variant)
                .expect("ready PBS draw");
            assert_eq!(resolved.kind, kind);
            assert!(!resolved.pipelines.is_empty());
        }
        assert!(registry.take_pending_draw_pipelines().is_empty());
        let stats = registry.pipeline_cache_diagnostics();
        assert_eq!(stats.insertions, 2);
        assert_eq!(stats.misses, 2);
        assert_eq!(stats.pending_entries, 0);
        assert_eq!(stats.failed_entries, 0);
        assert_eq!(registry.warned.lock().len(), 2);

        // The matrix scene has no probes. Its specialized pipeline must validate
        // with the same Metal limits and coexist with the general pipeline.
        let no_probes = MaterialPipelineVariantSpec {
            shader_specialization: variant.shader_specialization.without_reflection_probes(),
            ..variant
        };
        registry.queue_pipeline_warmup(&kind, &desc, no_probes);
        assert!(registry.take_pending_draw_pipelines().is_empty());
        registry.cache.finish_one_build_for_tests();
        let specialized = registry
            .pipeline_for_resolved_kind(220, &kind, &desc, no_probes)
            .expect("ready PBS draw without reflection probes");
        assert_eq!(specialized.kind, kind);
        assert_eq!(registry.pipeline_cache_diagnostics().insertions, 3);
    }

    #[test]
    fn headless_ready_null_does_not_mask_pending_pbs_or_wait_on_permanent_failure() {
        // The default 16 sampled textures cannot fit the 9 frame + 9 PBS textures.
        let (registry, desc, variant) = setup_with_device(&wgpu::DeviceDescriptor::default(), true);
        let kind = RasterPipelineKind::EmbeddedStem(Arc::from("pbsmetallic_default"));
        assert!(registry.null_pipeline_for_variant(&desc, variant).is_none());
        assert_eq!(
            registry.take_pending_draw_pipelines(),
            HashSet::from([RasterPipelineKind::Null])
        );
        registry.cache.finish_one_build_for_tests();
        for _ in 0..2 {
            let fallback = registry
                .pipeline_for_resolved_kind(220, &kind, &desc, variant)
                .expect("Null is already available");
            assert_eq!(fallback.kind, RasterPipelineKind::Null);
            assert_eq!(
                registry.take_pending_draw_pipelines(),
                HashSet::from([kind.clone()])
            );
        }
        registry.cache.finish_one_build_for_tests();
        for shader_id in 220..224 {
            let resolved = registry
                .pipeline_for_resolved_kind(shader_id, &kind, &desc, variant)
                .expect("validation failures should still draw the fallback");
            assert_eq!(resolved.kind, RasterPipelineKind::Null);
        }
        let stats = registry.pipeline_cache_diagnostics();
        assert_eq!(stats.failed_entries, 1);
        assert_eq!(stats.pending_entries, 0);
        assert!(registry.take_pending_draw_pipelines().is_empty());
        assert_eq!(registry.warned.lock().len(), 3);
    }

    #[test]
    fn interactive_pending_warning_does_not_hide_validation_failure() {
        let (registry, desc, variant) = setup();
        let kind = RasterPipelineKind::EmbeddedStem(Arc::from("unlit_default"));
        let source = registry
            .asset_graph
            .shader_source_snapshot(&kind, variant.permutation);
        registry.cache.queue_warmup(
            &kind,
            &desc,
            variant,
            source.generation,
            Some(Arc::from("invalid WGSL")),
        );
        let resolve = || registry.pipeline_for_resolved_kind(7, &kind, &desc, variant);
        // Neither worker result is visible until a later frame drains it.
        assert!(resolve().is_none());
        assert!(resolve().is_none());
        assert!(registry.take_pending_draw_pipelines().is_empty());
        assert_eq!(registry.warned.lock().len(), 2);
        registry.cache.finish_one_build_for_tests();
        registry.cache.finish_one_build_for_tests();
        for _ in 0..2 {
            assert_eq!(
                resolve().expect("ready fallback").kind,
                RasterPipelineKind::Null
            );
        }
        assert_eq!(registry.warned.lock().len(), 3);
    }

    #[test]
    fn rejected_shader_is_not_cached_and_resolves_to_null() {
        let (registry, desc, variant) = setup();
        let kind = RasterPipelineKind::EmbeddedStem(Arc::from("unlit_default"));
        let source = registry
            .asset_graph
            .shader_source_snapshot(&kind, variant.permutation);
        registry.cache.queue_warmup(
            &kind,
            &desc,
            variant,
            source.generation,
            Some(Arc::from("invalid WGSL")),
        );
        registry.cache.finish_one_build_for_tests();

        let stats = registry.pipeline_cache_diagnostics();
        assert_eq!(stats.shader_module_entries, 0);
        assert_eq!(stats.shader_module_insertions, 0);
        assert_eq!(stats.ready_entries, 0);
        assert_eq!(stats.failed_entries, 1);
        let resolve = || registry.pipeline_for_resolved_kind(7, &kind, &desc, variant);
        assert!(resolve().is_none());
        registry.cache.finish_one_build_for_tests();
        let fallback = resolve().expect("ready fallback after shader validation failed");
        assert_eq!(fallback.kind, RasterPipelineKind::Null);
        assert_eq!(fallback.pipelines.len(), 1);
    }

    #[test]
    fn rejected_pipeline_fails_the_set_but_keeps_the_valid_module() {
        let (registry, desc, variant) = setup();
        let kind = RasterPipelineKind::EmbeddedStem(Arc::from("unlit_default"));
        let invalid = MaterialPipelineDesc {
            sample_count: 3,
            ..desc
        };
        registry.queue_pipeline_warmup(&kind, &invalid, variant);
        registry.cache.finish_one_build_for_tests();

        let stats = registry.pipeline_cache_diagnostics();
        assert_eq!(stats.shader_module_entries, 1);
        assert_eq!(stats.ready_entries, 0);
        assert_eq!(stats.failed_entries, 1);
        assert_eq!(stats.pending_entries, 0);

        registry.queue_pipeline_warmup(&kind, &desc, variant);
        registry.cache.finish_one_build_for_tests();
        let valid = registry
            .pipeline_for_resolved_kind(7, &kind, &desc, variant)
            .expect("valid descriptor should reuse the shader module");
        assert_eq!(valid.kind, kind);
        assert_eq!(registry.pipeline_cache_diagnostics().shader_module_hits, 1);
    }

    #[test]
    fn null_warmup_is_reused_across_material_and_depth_offset_changes() {
        let (registry, desc, base) = setup();
        let mut variant = MaterialPipelineVariantSpec {
            shader_specialization: MaterialShaderSpecializationKey::from_variant_bits(0x44),
            blend_mode: MaterialBlendMode::UnityBlend { src: 5, dst: 10 },
            pass_routing: MaterialPassRouting { alpha_test: true },
            ..base
        };
        for factor in [1.0, 2.0] {
            variant.render_state.depth_offset = MaterialDepthOffsetState::new(factor, 0);
            registry.queue_pipeline_warmup(&RasterPipelineKind::Null, &desc, variant);
        }
        assert_eq!(registry.pipeline_cache_diagnostics().warmup_queued, 1);
        registry.cache.finish_one_build_for_tests();
        assert!(registry.null_pipeline_for_variant(&desc, base).is_some());
        assert!(
            registry
                .pipeline_for_resolved_kind(7, &RasterPipelineKind::Null, &desc, base)
                .is_some()
        );
    }
}
