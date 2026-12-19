//! Errors when building reflective raster mesh pipelines from runtime shader package WGSL.

use thiserror::Error;

use super::wgsl_reflect::ReflectError;

/// Failure to load packaged WGSL, reflect bind layouts, or build a material pipeline.
#[derive(Debug, Error)]
pub enum PipelineBuildError {
    /// Naga parse/validate or bind layout rules failed for the shader source.
    #[error(transparent)]
    Reflect(#[from] ReflectError),
    /// The device rejected a shader, pipeline, layout or material bind group.
    #[error("material GPU resource creation failed: {0}")]
    Gpu(#[source] wgpu::Error),
    /// No runtime shader package WGSL payload for `stem`.
    #[error("shader package WGSL missing for composed stem `{0}` (run build with shaders/)")]
    MissingEmbeddedShader(String),
    /// The active device does not expose all features required by the shader package target.
    #[error("shader package WGSL `{stem}` requires unavailable device features {missing:?}")]
    MissingDeviceFeatures {
        /// Composed material target stem that declared the feature requirement.
        stem: String,
        /// Required feature bits absent from the active device.
        missing: wgpu::Features,
    },
    /// Reflective pipeline build was invoked with no pass descriptors (invalid stem or build output).
    #[error("reflective raster pipeline requires at least one pass (stem `{label}`)")]
    EmptyPasses {
        /// Material stem label used in pipeline creation.
        label: String,
    },
}

/// wgpu reports Metal shader linkage failures as internal errors. Check both
/// scopes before caching a handle, leaving OOM to the device health handler.
pub(super) struct MaterialErrorScopes {
    validation: wgpu::ErrorScopeGuard,
    internal: wgpu::ErrorScopeGuard,
}

impl MaterialErrorScopes {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        Self {
            validation,
            internal,
        }
    }

    pub(super) fn check(self) -> Result<(), PipelineBuildError> {
        let validation = pollster::block_on(self.validation.pop());
        let internal = pollster::block_on(self.internal.pop());
        match validation.or(internal) {
            Some(error) => Err(PipelineBuildError::Gpu(error)),
            None => Ok(()),
        }
    }
}
