//! Resolve storage before allocation using the device's enabled sampling and compression features.

use crate::shared::{
    ColorProfile, SetCubemapFormat, SetTexture2DFormat, SetTexture3DFormat, TextureFormat,
};

use super::super::decode::needs_rgba8_unpack;
use super::super::format::pick_wgpu_storage_format;

/// Decides GPU storage format for a new 2D texture from host [`SetTexture2DFormat`].
pub fn resolve_texture2d_wgpu_format(
    device: &wgpu::Device,
    fmt: &SetTexture2DFormat,
) -> wgpu::TextureFormat {
    resolve_wgpu_format(
        device.features(),
        fmt.format,
        fmt.profile,
        wgpu::TextureDimension::D2,
        fmt.width,
        fmt.height,
    )
}

/// Decides GPU storage format for a new 3D texture from host [`SetTexture3DFormat`].
pub fn resolve_texture3d_wgpu_format(
    device: &wgpu::Device,
    fmt: &SetTexture3DFormat,
) -> wgpu::TextureFormat {
    resolve_wgpu_format(
        device.features(),
        fmt.format,
        fmt.profile,
        wgpu::TextureDimension::D3,
        fmt.width,
        fmt.height,
    )
}

/// Cubemaps are 2D arrays and can use the same native block formats as 2D textures.
pub fn resolve_cubemap_wgpu_format(
    device: &wgpu::Device,
    fmt: &SetCubemapFormat,
) -> wgpu::TextureFormat {
    resolve_wgpu_format(
        device.features(),
        fmt.format,
        fmt.profile,
        wgpu::TextureDimension::D2,
        fmt.size,
        fmt.size,
    )
}

fn resolve_wgpu_format(
    features: wgpu::Features,
    host: TextureFormat,
    profile: ColorProfile,
    dimension: wgpu::TextureDimension,
    width: i32,
    height: i32,
) -> wgpu::TextureFormat {
    if !needs_rgba8_unpack(host)
        && let Some(format) = pick_wgpu_storage_format(features, host, profile, dimension)
    {
        // The base extent of a compressed texture must contain whole blocks.
        let (block_width, block_height) = format.block_dimensions();
        if (width.max(0) as u32).is_multiple_of(block_width)
            && (height.max(0) as u32).is_multiple_of(block_height)
        {
            return format;
        }
    }
    match profile {
        ColorProfile::SRGB | ColorProfile::SRGBAlpha => wgpu::TextureFormat::Rgba8UnormSrgb,
        ColorProfile::Linear => wgpu::TextureFormat::Rgba8Unorm,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::{
        Features,
        TextureDimension::{D2, D3},
        TextureFormat as Gpu,
    };

    #[test]
    fn bc_volumes_require_both_bc_and_sliced_3d() {
        let bc = Features::TEXTURE_COMPRESSION_BC;
        let sliced = Features::TEXTURE_COMPRESSION_BC_SLICED_3D;
        let resolve = |features, dimension, width| {
            resolve_wgpu_format(
                features,
                TextureFormat::BC1,
                ColorProfile::SRGB,
                dimension,
                width,
                4,
            )
        };
        for features in [Features::empty(), bc, sliced] {
            assert_eq!(resolve(features, D3, 4), Gpu::Rgba8UnormSrgb);
        }
        assert_eq!(resolve(bc | sliced, D3, 4), Gpu::Bc1RgbaUnormSrgb);
        assert_eq!(resolve(bc, D2, 4), Gpu::Bc1RgbaUnormSrgb);
        assert_eq!(resolve(bc, D2, 3), Gpu::Rgba8UnormSrgb);
    }

    #[test]
    fn etc2_volumes_and_packed_textures_take_the_rgba8_path() {
        let resolve = |host, dimension| {
            resolve_wgpu_format(
                Features::TEXTURE_COMPRESSION_ETC2,
                host,
                ColorProfile::Linear,
                dimension,
                4,
                4,
            )
        };
        assert_eq!(resolve(TextureFormat::ETC2RGB, D2), Gpu::Etc2Rgb8Unorm);
        assert_eq!(resolve(TextureFormat::ETC2RGB, D3), Gpu::Rgba8Unorm);
        assert_eq!(resolve(TextureFormat::R8, D2), Gpu::Rgba8Unorm);
    }

    #[test]
    fn float_storage_preserves_channel_count_and_requires_filtering() {
        for (host, native, fallback) in [
            (TextureFormat::RFloat, Gpu::R32Float, Gpu::R16Float),
            (TextureFormat::RGFloat, Gpu::Rg32Float, Gpu::Rg16Float),
            (TextureFormat::RGBAFloat, Gpu::Rgba32Float, Gpu::Rgba16Float),
            (TextureFormat::ARGBFloat, Gpu::Rgba32Float, Gpu::Rgba16Float),
        ] {
            for dimension in [D2, D3] {
                let resolve = |features| {
                    resolve_wgpu_format(features, host, ColorProfile::Linear, dimension, 1, 1)
                };
                assert_eq!(resolve(Features::empty()), fallback);
                assert_eq!(resolve(Features::FLOAT32_FILTERABLE), native);
            }
        }
    }
}
