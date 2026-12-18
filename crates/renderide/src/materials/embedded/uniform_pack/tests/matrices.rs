//! Column-major matrix packing for embedded material uniforms.

use super::super::*;
use super::common::*;
use crate::materials::host_data::PropertyIdRegistry;
use crate::materials::reflect_raster_material_wgsl;

#[test]
fn cubemap_projection_packs_all_rotation_columns_and_property_block_override() {
    let wgsl = crate::embedded_shaders::embedded_target_wgsl("cubemapprojection_default")
        .expect("embedded CubemapProjection shader");
    let reflected = reflect_raster_material_wgsl(wgsl).expect("CubemapProjection layout");
    let block = reflected.material_uniform.as_ref().expect("material block");
    let rotation = &block.fields["_Rotation"];
    assert_eq!(rotation.kind, ReflectedUniformScalarKind::Mat4x4);
    assert_eq!(rotation.size, 64);

    let registry = PropertyIdRegistry::new();
    let ids = StemEmbeddedPropertyIds::build(&registry, &reflected);
    let pid = registry.intern("_Rotation");
    let mut store = MaterialPropertyStore::new();
    let columns = [
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
        [13.0, 14.0, 15.0, 16.0],
    ];
    // The IPC cursor reads the raw Mat4 bytes as [f32; 16].
    let matrix = bytemuck::cast(glam::Mat4::from_cols_array_2d(&columns));
    store.set_material(7, pid, MaterialPropertyValue::Float4x4(matrix));
    store.set_property_block(8, pid, MaterialPropertyValue::Float4x4(matrix.map(|v| -v)));

    let (texture, texture3d, cubemap, render_texture, video_texture) = empty_texture_pools();
    let pools = EmbeddedTexturePools {
        texture: &texture,
        texture3d: &texture3d,
        cubemap: &cubemap,
        render_texture: &render_texture,
        video_texture: &video_texture,
    };
    let ctx = UniformPackTextureContext {
        pools: &pools,
        primary_texture_2d: -1,
    };
    for (slot, sign) in [(None, 1.0), (Some(8), -1.0)] {
        let lookup = MaterialPropertyLookupIds {
            mesh_property_block_slot0: slot,
            ..lookup(7)
        };
        let bytes = build_embedded_uniform_bytes(&reflected, &ids, &store, lookup, &ctx)
            .expect("material uniform bytes");
        for (column, values) in columns.iter().enumerate() {
            assert_eq!(
                read_f32x4(&bytes, rotation.offset as usize + column * 16),
                values.map(|v| v * sign)
            );
        }
    }
}
