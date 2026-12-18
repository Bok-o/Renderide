//! Errors when building reflective raster mesh pipelines from runtime shader package WGSL.

use thiserror::Error;

use super::wgsl_reflect::ReflectError;

/// Failure to load packaged WGSL, reflect bind layouts, or build a material pipeline.
#[derive(Debug, Error)]
pub enum PipelineBuildError {
    /// Naga parse/validate or bind layout rules failed for the shader source.
    #[error(transparent)]
    Reflect(#[from] ReflectError),
    /// The device rejected a shader module, pipeline layout, or render pipeline descriptor.
    #[error("material pipeline validation failed: {0}")]
    Validation(#[source] wgpu::Error),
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

/// Resolve the worker's thread-local scope before publishing any handles it created.
pub(super) fn check_validation_scope(
    scope: wgpu::ErrorScopeGuard,
) -> Result<(), PipelineBuildError> {
    match pollster::block_on(scope.pop()) {
        Some(error) => Err(PipelineBuildError::Validation(error)),
        None => Ok(()),
    }
}
