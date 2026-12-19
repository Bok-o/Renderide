//! Mesh material-slot sentinel handling for world-mesh draw preparation.

/// Host material id used when a mesh renderer has a missing material slot.
pub(crate) const MISSING_MATERIAL_ASSET_ID: i32 = -1;

/// Returns the normalized material/property-block pair for draw and cache resolution.
#[inline]
pub(crate) fn normalized_material_slot(
    material_asset_id: i32,
    property_block_id: Option<i32>,
) -> Option<(i32, Option<i32>)> {
    (material_asset_id > MISSING_MATERIAL_ASSET_ID)
        .then_some((material_asset_id, property_block_id))
}
