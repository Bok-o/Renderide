use super::*;
use crate::shared::{ReflectionProbeClear, ReflectionProbeState, ReflectionProbeType};

#[test]
fn closed_space_filter_matches_runtime_cubemap_space() {
    let mut spaces = HashSet::new();
    spaces.insert(RenderSpaceId(7));

    assert!(specular_ibl_key_matches_closed_spaces(
        &SkyboxIblKey::RuntimeCubemap {
            render_space_id: 7,
            instance_id: 7,
            generation: 1,
            mip_levels: 1,
            storage_v_inverted: true,
            face_size: 128,
        },
        &spaces,
    ));
}

#[test]
fn closed_space_filter_does_not_match_uploaded_asset_keys() {
    let mut spaces = HashSet::new();
    spaces.insert(RenderSpaceId(7));

    assert!(!specular_ibl_key_matches_closed_spaces(
        &SkyboxIblKey::Cubemap {
            material_asset_id: 21,
            material_generation: 1,
            route_hash: 99,
            asset_id: 7,
            allocation_generation: 1,
            mip_levels_resident: 1,
            content_generation: 1,
            storage_v_inverted: false,
            face_size: 128,
        },
        &spaces,
    ));
}

#[test]
fn mark_dirty_spaces_invalidates_sync_signature() {
    let mut system = ReflectionProbeSpecularSystem::new();
    system.sync_signature = Some(SpecularSyncSignature {
        face_size: 256,
        max_local_reflection_probes: 4,
        ready: Vec::new(),
    });

    system.mark_render_spaces_dirty([RenderSpaceId(7)]);

    assert!(system.dirty_spaces.contains(&RenderSpaceId(7)));
    assert!(system.sync_signature.is_none());
}

#[test]
fn final_ready_generation_requires_the_same_instance_mode_and_generation() {
    let mut system = ReflectionProbeSpecularSystem::new();
    let key = capture_key(3);
    system.runtime_final_ready_generation.insert(key, 42);
    assert_eq!(
        system.runtime_capture_status(key, 42),
        RuntimeCaptureStatus::Ready
    );
    assert_eq!(
        system.runtime_capture_status(key, 41),
        RuntimeCaptureStatus::Missing
    );
    assert_eq!(
        system.runtime_capture_status(capture_key(4), 42),
        RuntimeCaptureStatus::Missing
    );
    let realtime = RuntimeReflectionProbeCaptureKey {
        realtime: true,
        ..key
    };
    assert_eq!(
        system.runtime_capture_status(realtime, 42),
        RuntimeCaptureStatus::Missing
    );
}

#[test]
fn purge_spaces_removes_final_ready_generations() {
    let mut system = ReflectionProbeSpecularSystem::new();
    let key = capture_key(3);
    system.runtime_final_ready_generation.insert(key, 42);
    let mut spaces = HashSet::new();
    spaces.insert(RenderSpaceId(7));

    system.purge_render_space_resources(&spaces);

    assert_eq!(
        system.runtime_capture_status(key, 42),
        RuntimeCaptureStatus::Missing
    );
}

#[test]
fn swap_move_preserves_only_the_surviving_generation_and_solid_color_cancels_it() {
    let mut system = ReflectionProbeSpecularSystem::new();
    let removed = capture_key(3);
    let moved = capture_key(4);
    system.runtime_final_ready_generation.insert(removed, 41);
    system.runtime_final_ready_generation.insert(moved, 42);
    let mut probe = ReflectionProbeEntry {
        instance_id: moved.instance_id,
        renderable_index: 0,
        transform_id: 1,
        state: ReflectionProbeState {
            r#type: ReflectionProbeType::OnChanges,
            intensity: 1.0,
            ..Default::default()
        },
    };
    let mut cache = CachedSpace::default();
    let identity = cache.summary.note_probe(moved.space_id, &probe);
    cache.summary.active_identities.insert(identity);
    let mut collected = CollectedProbeResources::default();
    collected.extend_cached(&cache);
    system.retain_active_sources(&collected);
    assert_eq!(
        system.runtime_capture_status(removed, 41),
        RuntimeCaptureStatus::Missing
    );
    assert_eq!(
        system.runtime_capture_status(moved, 42),
        RuntimeCaptureStatus::Ready
    );

    probe.state.clear_flags = ReflectionProbeClear::Color;
    probe.state.flags = 1;
    let mut cache = CachedSpace::default();
    let solid = cache.summary.note_probe(moved.space_id, &probe);
    assert_ne!(identity, solid);
    cache.summary.active_identities.insert(solid);
    let mut collected = CollectedProbeResources::default();
    collected.extend_cached(&cache);
    system.retain_active_sources(&collected);
    assert_eq!(
        system.runtime_capture_status(moved, 42),
        RuntimeCaptureStatus::Missing
    );
}

#[test]
fn space_summary_normalize_orders_ready_rows() {
    let mut summary = CachedSpaceSummary {
        ready: vec![
            ready_summary(RenderSpaceId(2), 0, 4, true),
            ready_summary(RenderSpaceId(1), 5, 5, false),
            ready_summary(RenderSpaceId(1), 4, 6, false),
            ready_summary(RenderSpaceId(1), 4, 4, true),
        ],
        ..Default::default()
    };

    summary.normalize();

    let order = summary
        .ready
        .iter()
        .map(|probe| {
            (
                probe.identity.space_id,
                probe.identity.renderable_index,
                probe.mip_levels,
                probe.has_sh2,
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        order,
        vec![
            (RenderSpaceId(1), 4, 4, true),
            (RenderSpaceId(1), 4, 6, false),
            (RenderSpaceId(1), 5, 5, false),
            (RenderSpaceId(2), 0, 4, true),
        ]
    );
}

#[test]
fn sync_signature_tracks_selection_inputs() {
    let ready = vec![ready_summary(RenderSpaceId(1), 2, 4, false)];
    let with_sh2 = vec![ready_summary(RenderSpaceId(1), 2, 4, true)];

    assert_ne!(
        SpecularSyncSignature {
            face_size: 128,
            max_local_reflection_probes: 4,
            ready: ready.clone(),
        },
        SpecularSyncSignature {
            face_size: 128,
            max_local_reflection_probes: 8,
            ready: ready.clone(),
        }
    );
    assert_ne!(
        SpecularSyncSignature {
            face_size: 128,
            max_local_reflection_probes: 4,
            ready,
        },
        SpecularSyncSignature {
            face_size: 128,
            max_local_reflection_probes: 4,
            ready: with_sh2,
        }
    );
}

#[test]
fn collected_resources_extend_cached_preserves_cached_probe_sets() {
    let capture_key = capture_key(9);
    let identity = ProbeIdentity {
        space_id: capture_key.space_id,
        renderable_index: 9,
        instance_id: 9,
        capture_key: Some(capture_key),
    };
    let key = runtime_key(capture_key.space_id, 9);
    let cache = CachedSpace {
        summary: CachedSpaceSummary {
            active_keys: std::iter::once(key.clone()).collect(),
            active_capture_keys: std::iter::once(capture_key).collect(),
            active_identities: std::iter::once(identity).collect(),
            ready: Vec::new(),
        },
        ready: Vec::new(),
    };
    let mut collected = CollectedProbeResources::default();

    collected.extend_cached(&cache);

    assert!(collected.active_keys.contains(&key));
    assert!(collected.active_capture_keys.contains(&capture_key));
    assert!(collected.active_identities.contains(&identity));
}

#[test]
fn new_system_reports_default_stats() {
    assert_eq!(
        ReflectionProbeSpecularSystem::new().last_stats(),
        MaintainStats::default()
    );
}

fn ready_summary(
    space_id: RenderSpaceId,
    renderable_index: i32,
    mip_levels: u32,
    has_sh2: bool,
) -> ReadyProbeSummary {
    ReadyProbeSummary {
        identity: ProbeIdentity {
            space_id,
            renderable_index,
            instance_id: renderable_index as u64,
            capture_key: None,
        },
        key: runtime_key(space_id, renderable_index),
        mip_levels,
        has_sh2,
    }
}

fn capture_key(instance_id: u64) -> RuntimeReflectionProbeCaptureKey {
    RuntimeReflectionProbeCaptureKey {
        space_id: RenderSpaceId(7),
        instance_id,
        realtime: false,
    }
}

fn runtime_key(space_id: RenderSpaceId, renderable_index: i32) -> SkyboxIblKey {
    SkyboxIblKey::RuntimeCubemap {
        render_space_id: space_id.0,
        instance_id: renderable_index as u64,
        generation: 1,
        mip_levels: 1,
        storage_v_inverted: true,
        face_size: 128,
    }
}
