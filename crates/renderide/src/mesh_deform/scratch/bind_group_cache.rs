//! Cached `wgpu::BindGroup`s keyed by the buffer identities they reference.
//!
//! wgpu handles compare by resource identity even when cloned or moved. Lookups borrow
//! them and only misses clone handles into the cache.

use std::sync::Arc;

use hashbrown::HashMap;

/// Mesh owner, scratch generation and ordered non-scratch buffer bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindGroupKey<B, const N: usize> {
    /// Asset whose removal or replacement invalidates this entry.
    pub mesh_asset_id: i32,
    /// Generation of the scratch buffers shared by all dispatches.
    pub scratch_generation: u64,
    /// Mesh and arena buffers in binding order.
    pub buffers: [B; N],
}

impl<B: Clone, const N: usize> BindGroupKey<&B, N> {
    /// Captures stable handle identities for a newly created bind group.
    pub fn into_owned(self) -> BindGroupKey<B, N> {
        BindGroupKey {
            mesh_asset_id: self.mesh_asset_id,
            scratch_generation: self.scratch_generation,
            buffers: self.buffers.map(Clone::clone),
        }
    }
}

/// Sparse delta and output bindings.
pub type BlendshapeBindGroupKey<B> = BindGroupKey<B, 2>;
/// Skinning input and output bindings.
pub type SkinningBindGroupKey<B> = BindGroupKey<B, 10>;

/// Group by owner for constant-time unloads. Each mesh uses only a few combinations of
/// primary, temporary and dummy streams, so hits compare those handles directly.
pub(super) struct MeshGroups<B, G, const N: usize> {
    by_mesh: HashMap<i32, Vec<(BindGroupKey<B, N>, G)>>,
}

impl<B: Eq, G, const N: usize> MeshGroups<B, G, N> {
    pub(super) fn get(&self, key: &BindGroupKey<&B, N>) -> Option<&G> {
        self.by_mesh
            .get(&key.mesh_asset_id)?
            .iter()
            .find_map(|(stored, group)| {
                (stored.scratch_generation == key.scratch_generation
                    && stored.buffers.each_ref() == key.buffers)
                    .then_some(group)
            })
    }

    /// Called on a miss while the scratch buffers are exclusively borrowed.
    pub(super) fn insert(&mut self, key: BindGroupKey<B, N>, group: G) {
        self.by_mesh
            .entry(key.mesh_asset_id)
            .or_insert_with(|| Vec::with_capacity(1))
            .push((key, group));
    }
}

/// Caches reusable bind groups for the blendshape scatter and skinning compute dispatches.
pub(super) struct BindGroupCaches<B = wgpu::Buffer, G = Arc<wgpu::BindGroup>> {
    pub(super) blendshape: MeshGroups<B, G, 2>,
    pub(super) skinning: MeshGroups<B, G, 10>,
    pub(super) mesh_generation: u64,
}

impl<B, G> Default for BindGroupCaches<B, G> {
    fn default() -> Self {
        Self {
            blendshape: MeshGroups {
                by_mesh: HashMap::new(),
            },
            skinning: MeshGroups {
                by_mesh: HashMap::new(),
            },
            mesh_generation: 0,
        }
    }
}

impl<B, G> BindGroupCaches<B, G> {
    /// Drop references on removal, replacement, or a missed window of mesh mutations.
    pub(super) fn sync_meshes(&mut self, generation: u64, changed_ids: Option<&[i32]>) {
        self.mesh_generation = generation;
        if let Some(ids) = changed_ids {
            for id in ids {
                self.blendshape.by_mesh.remove(id);
                self.skinning.by_mesh.remove(id);
            }
        } else {
            self.clear();
        }
    }

    /// Scratch and skin arena replacements affect both pipelines.
    pub(super) fn clear(&mut self) {
        self.blendshape.by_mesh.clear();
        self.skinning.by_mesh.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key<const N: usize>(mesh_asset_id: i32) -> BindGroupKey<u64, N> {
        BindGroupKey {
            mesh_asset_id,
            scratch_generation: 7,
            buffers: std::array::from_fn(|i| i as u64 + 10),
        }
    }

    #[test]
    fn borrowed_lookup_tracks_resource_identity_instead_of_the_handle_location() {
        let mut cache = BindGroupCaches::<u64, u32>::default();
        let mut ids = key::<10>(4).buffers;
        fn query(buffers: [&u64; 10]) -> SkinningBindGroupKey<&u64> {
            SkinningBindGroupKey {
                mesh_asset_id: 4,
                scratch_generation: 7,
                buffers,
            }
        }
        cache
            .skinning
            .insert(query(ids.each_ref()).into_owned(), 42);
        let moved = ids;
        assert_eq!(cache.skinning.get(&query(moved.each_ref())), Some(&42));
        ids[9] += 1;
        assert_eq!(cache.skinning.get(&query(ids.each_ref())), None);
        let newer = SkinningBindGroupKey {
            scratch_generation: 8,
            ..query(moved.each_ref())
        };
        assert_eq!(cache.skinning.get(&newer), None);
    }

    #[test]
    fn mesh_replacement_and_unload_drop_both_groups_but_preserve_other_meshes() {
        let mut cache = BindGroupCaches::default();
        cache.blendshape.insert(key(1), 1);
        cache.skinning.insert(key(1), 1);
        for id in 2..502 {
            cache.blendshape.insert(key(id), id);
            cache.skinning.insert(key(id), id);
            cache.sync_meshes(id as u64, Some(&[id]));
            assert_eq!(cache.blendshape.by_mesh.len(), 1);
            assert_eq!(cache.skinning.by_mesh.len(), 1);
        }
        assert!(cache.blendshape.by_mesh.contains_key(&1));
        assert!(cache.skinning.by_mesh.contains_key(&1));
        cache.sync_meshes(502, Some(&[1]));
        assert_eq!(cache.mesh_generation, 502);
        assert!(cache.blendshape.by_mesh.is_empty());
        assert!(cache.skinning.by_mesh.is_empty());
    }

    #[test]
    fn replacing_one_mesh_drops_all_of_its_buffer_variants() {
        let mut cache = BindGroupCaches::default();
        let group = Arc::new(42);
        let mut alternate = key::<10>(9);
        alternate.buffers[0] = 100;
        cache.skinning.insert(key(9), Arc::clone(&group));
        cache.skinning.insert(alternate, Arc::clone(&group));
        cache.blendshape.insert(key(9), Arc::clone(&group));
        cache.sync_meshes(1, Some(&[]));
        assert_eq!(Arc::strong_count(&group), 4);
        cache.sync_meshes(2, Some(&[9, 9]));
        assert_eq!(Arc::strong_count(&group), 1);
    }

    #[test]
    fn lost_mutation_history_or_arena_growth_clears_both_caches() {
        let mut cache = BindGroupCaches::default();
        cache.blendshape.insert(key(1), 1);
        cache.skinning.insert(key(1), 1);
        cache.sync_meshes(5000, None);
        assert!(cache.blendshape.by_mesh.is_empty());
        assert!(cache.skinning.by_mesh.is_empty());
        cache.blendshape.insert(key(2), 2);
        cache.skinning.insert(key(2), 2);
        cache.clear();
        assert!(cache.blendshape.by_mesh.is_empty());
        assert!(cache.skinning.by_mesh.is_empty());
    }
}
