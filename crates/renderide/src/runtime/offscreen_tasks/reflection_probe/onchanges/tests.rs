//! Exercise the production queue with the owning probe id in place of GPU targets.

use super::*;
use crate::shared::ReflectionProbeClear;

const SPACE: RenderSpaceId = RenderSpaceId(5);

fn probe(instance_id: u64, resolution: i32) -> ReflectionProbeEntry {
    let renderable_index = instance_id as i32 - 1;
    ReflectionProbeEntry {
        instance_id,
        renderable_index,
        transform_id: 0,
        state: ReflectionProbeState {
            renderable_index,
            intensity: 1.0,
            resolution,
            r#type: ReflectionProbeType::Realtime,
            time_slicing_mode: ReflectionProbeTimeSlicingMode::IndividualFaces,
            ..Default::default()
        },
    }
}

fn scene(probes: &[ReflectionProbeEntry]) -> SceneCoordinator {
    let mut scene = SceneCoordinator::new();
    scene.test_seed_space_identity_worlds(SPACE, Vec::new(), Vec::new());
    scene.test_push_reflection_probes(SPACE, probes.iter().cloned());
    scene
}

fn request(probe: &ReflectionProbeEntry, unique_id: i32) -> ReflectionProbeOnChangesRenderRequest {
    ReflectionProbeOnChangesRenderRequest {
        render_space_id: SPACE.0,
        instance_id: probe.instance_id,
        renderable_index: probe.renderable_index,
        unique_id,
    }
}

#[derive(Default)]
struct Tick {
    turns: Vec<u64>,
    starts: Vec<u64>,
    published: Vec<(u64, u64)>,
    results: Vec<(i32, u8)>,
}

fn tick(
    queue: &mut RuntimeProbeCaptures<u64>,
    scene: &SceneCoordinator,
    status: RuntimeCaptureStatus,
) -> Tick {
    let live = LiveProbes::collect(scene, |_| false);
    let mut tick = Tick::default();
    let mut results = Vec::new();
    queue.begin_tick();
    queue.reconcile(&live, |_, _| status, &mut results);
    let mut face_count = 0;
    let completed = queue.advance(&live, &mut results, |step, previous_target| {
        let id = step.probe.instance_id;
        assert_eq!(step.key.instance_id, id);
        if let Some(owner) = previous_target {
            assert_eq!(
                owner, id,
                "a different probe must never inherit partial faces"
            );
        } else {
            tick.starts.push(id);
            assert_eq!(step.faces[0], ProbeCubeFace::PosX);
        }
        tick.turns.push(id);
        face_count += step.faces.len();
        Ok(id)
    });
    assert!(face_count <= CUBE_FACE_COUNT);
    assert!(queue.jobs.iter().map(|job| job.stage.bytes()).sum::<u64>() <= MAX_CAPTURE_BYTES);
    // A second driver drain in the same tick must not advance individual faces again.
    queue.advance(&live, &mut results, |_, _| panic!("second face budget"));
    for capture in completed {
        assert_eq!(capture.targets, capture.key.instance_id);
        tick.published
            .push((capture.key.instance_id, capture.generation));
    }
    for result in results {
        tick.results
            .push((result.render_probe_unique_id, result.require_reset));
    }
    tick
}

#[test]
fn four_large_probes_wait_for_shared_memory_before_allocating() {
    let scene = scene(&(1..=4).map(|id| probe(id, 2048)).collect::<Vec<_>>());
    let extent = runtime_extent(2048).unwrap();
    assert_eq!(extent.mip_levels, 1);
    assert_eq!(
        extent.cube().target_bytes(PROBE_TASK_COLOR_FORMAT),
        384 * 1024 * 1024
    );
    let mut queue = RuntimeProbeCaptures::new();
    let first = tick(&mut queue, &scene, RuntimeCaptureStatus::Filtering);
    assert_eq!(first.starts, [1, 2]);
    assert_eq!(queue.next_generation, 3);
    for _ in 1..5 {
        let next = tick(&mut queue, &scene, RuntimeCaptureStatus::Filtering);
        assert!(next.starts.is_empty());
        assert_eq!(next.turns, [1, 2]);
    }
    assert_eq!(
        tick(&mut queue, &scene, RuntimeCaptureStatus::Filtering).published,
        [(1, 1), (2, 2)]
    );
    // Two colors still being filtered leave space for one new cube and its depth targets.
    assert_eq!(
        tick(&mut queue, &scene, RuntimeCaptureStatus::Filtering).starts,
        [3]
    );
    assert_eq!(
        tick(&mut queue, &scene, RuntimeCaptureStatus::Ready).starts,
        [4]
    );
}

#[test]
fn individual_faces_rotate_when_more_probes_fit_in_memory_than_fit_in_one_tick() {
    let scene = scene(&(1..=8).map(|id| probe(id, 32)).collect::<Vec<_>>());
    let mut queue = RuntimeProbeCaptures::new();
    let mut completed = Vec::new();
    for turn in 0..8 {
        let next = tick(&mut queue, &scene, RuntimeCaptureStatus::Filtering);
        let expected = (0..6)
            .map(|face| (turn * 6 + face) % 8 + 1)
            .collect::<Vec<_>>();
        assert_eq!(next.turns, expected);
        completed.extend(next.published);
    }
    assert_eq!(completed, (1..=8).map(|id| (id, id)).collect::<Vec<_>>());
}

#[test]
fn all_at_once_and_onchanges_share_faces_and_requeue_at_the_tail() {
    let mut a = probe(1, 128);
    a.state.r#type = ReflectionProbeType::OnChanges;
    a.state.time_slicing_mode = ReflectionProbeTimeSlicingMode::NoTimeSlicing;
    let mut b = probe(2, 128);
    b.state.time_slicing_mode = ReflectionProbeTimeSlicingMode::AllFacesAtOnce;
    let scene = scene(&[a.clone(), b]);
    let mut queue = RuntimeProbeCaptures::new();
    queue.queue_onchanges(vec![request(&a, 20)]);
    assert_eq!(
        tick(&mut queue, &scene, RuntimeCaptureStatus::Ready).published,
        [(1, 1)]
    );
    queue.queue_onchanges(vec![request(&a, 21)]);
    let next = tick(&mut queue, &scene, RuntimeCaptureStatus::Ready);
    assert_eq!(next.results, [(20, 0)]);
    assert_eq!(next.published, [(2, 2)]);
    assert_eq!(
        tick(&mut queue, &scene, RuntimeCaptureStatus::Ready).published,
        [(1, 3)]
    );
    let next = tick(&mut queue, &scene, RuntimeCaptureStatus::Ready);
    assert_eq!(next.results, [(21, 0)]);
    assert_eq!(next.published, [(2, 4)]);
}

#[test]
fn a_blocked_large_probe_gets_a_turn_before_new_small_captures() {
    let scene = scene(&[probe(1, 2048), probe(2, 3000), probe(3, 16)]);
    let mut queue = RuntimeProbeCaptures::new();
    for _ in 0..6 {
        assert_eq!(
            tick(&mut queue, &scene, RuntimeCaptureStatus::Ready).turns,
            [1]
        );
    }
    assert_eq!(
        tick(&mut queue, &scene, RuntimeCaptureStatus::Ready).starts,
        [2, 3]
    );
}

#[test]
fn impossible_request_fails_without_blocking_later_probes() {
    let mut a = probe(1, i32::MAX);
    a.state.r#type = ReflectionProbeType::OnChanges;
    let mut queue = RuntimeProbeCaptures::new();
    queue.queue_onchanges(vec![request(&a, 18)]);
    let scene = scene(&[a, probe(2, 64)]);
    let next = tick(&mut queue, &scene, RuntimeCaptureStatus::Filtering);
    assert_eq!(next.results, [(18, 1)]);
    assert_eq!(next.starts, [2]);
    assert_eq!(queue.next_generation, 2);
}

#[test]
fn realtime_replacement_never_reuses_partial_targets_or_a_pending_generation() {
    for mode in [
        ReflectionProbeTimeSlicingMode::IndividualFaces,
        ReflectionProbeTimeSlicingMode::AllFacesAtOnce,
    ] {
        let mut a = probe(1, 256);
        a.state.time_slicing_mode = mode;
        let mut replacement = a.clone();
        replacement.instance_id = 2;
        let mut queue = RuntimeProbeCaptures::new();
        let initial = tick(&mut queue, &scene(&[a]), RuntimeCaptureStatus::Filtering);
        assert_eq!(initial.starts, [1]);
        let next = tick(
            &mut queue,
            &scene(&[replacement]),
            RuntimeCaptureStatus::Filtering,
        );
        assert_eq!(next.starts, [2]);
        assert_eq!(queue.jobs.len(), 1);
        assert_eq!(queue.next_generation, 3);
    }
}

#[test]
fn a_whole_cube_gets_the_next_tick_after_an_individual_face() {
    let mut all = probe(2, 64);
    all.state.time_slicing_mode = ReflectionProbeTimeSlicingMode::AllFacesAtOnce;
    let scene = scene(&[probe(1, 64), all, probe(3, 64)]);
    let mut queue = RuntimeProbeCaptures::new();
    assert_eq!(
        tick(&mut queue, &scene, RuntimeCaptureStatus::Ready).turns,
        [1]
    );
    assert_eq!(
        tick(&mut queue, &scene, RuntimeCaptureStatus::Ready).published,
        [(2, 2)]
    );
    assert_eq!(
        tick(&mut queue, &scene, RuntimeCaptureStatus::Ready).turns,
        [3, 1]
    );
}

#[test]
fn individual_faces_follow_only_the_surviving_instance_after_a_swap() {
    let mut a = probe(1, 256);
    a.state.r#type = ReflectionProbeType::OnChanges;
    let mut b = probe(2, 256);
    b.state.r#type = ReflectionProbeType::OnChanges;
    let mut queue = RuntimeProbeCaptures::new();
    queue.queue_onchanges(vec![request(&a, 10), request(&b, 20)]);
    let initial = scene(&[a.clone(), b.clone()]);
    assert_eq!(
        tick(&mut queue, &initial, RuntimeCaptureStatus::Filtering).starts,
        [1, 2]
    );
    queue.queue_onchanges(vec![request(&a, 11)]);
    b.renderable_index = 0;
    b.state.renderable_index = 0;
    let mut c = probe(3, 256);
    c.state.r#type = ReflectionProbeType::OnChanges;
    c.renderable_index = 1;
    c.state.renderable_index = 1;
    queue.queue_onchanges(vec![request(&b, 21), request(&c, 30)]);
    let after_swap = scene(&[b, c]);
    let next = tick(&mut queue, &after_swap, RuntimeCaptureStatus::Filtering);
    assert_eq!(next.results, [(10, 1), (11, 1)]);
    assert_eq!(next.starts, [3]);
    for _ in 0..3 {
        tick(&mut queue, &after_swap, RuntimeCaptureStatus::Filtering);
    }
    assert_eq!(
        tick(&mut queue, &after_swap, RuntimeCaptureStatus::Filtering).published,
        [(2, 2)]
    );
    let next = tick(&mut queue, &after_swap, RuntimeCaptureStatus::Ready);
    assert_eq!(next.results, [(20, 0)]);
    assert_eq!(next.starts, [2]);
    assert_eq!(next.published, [(3, 3)]);
}

#[test]
fn solid_color_finishes_active_and_queued_ids_and_switching_back_starts_fresh() {
    for mode in [
        ReflectionProbeTimeSlicingMode::IndividualFaces,
        ReflectionProbeTimeSlicingMode::AllFacesAtOnce,
    ] {
        let mut a = probe(1, 64);
        a.state.r#type = ReflectionProbeType::OnChanges;
        a.state.time_slicing_mode = mode;
        let original = scene(&[a.clone()]);
        let mut queue = RuntimeProbeCaptures::new();
        queue.queue_onchanges(vec![request(&a, 50)]);
        assert_eq!(
            tick(&mut queue, &original, RuntimeCaptureStatus::Filtering).starts,
            [1]
        );
        queue.queue_onchanges(vec![request(&a, 51)]);
        let mut solid = a.clone();
        solid.state.clear_flags = ReflectionProbeClear::Color;
        solid.state.flags = 1;
        let cancelled = tick(
            &mut queue,
            &scene(&[solid]),
            RuntimeCaptureStatus::Filtering,
        );
        assert!(cancelled.turns.is_empty());
        assert_eq!(cancelled.results, [(50, 0), (51, 0)]);
        assert!(queue.jobs.is_empty());
        queue.queue_onchanges(vec![request(&a, 52)]);
        assert_eq!(
            tick(&mut queue, &original, RuntimeCaptureStatus::Filtering).starts,
            [1]
        );
        assert_eq!(queue.next_generation, 3);
    }
}

#[test]
fn disabled_specular_does_not_pin_captures_or_block_an_onchanges_request() {
    let mut a = probe(1, 64);
    a.state.r#type = ReflectionProbeType::OnChanges;
    a.state.time_slicing_mode = ReflectionProbeTimeSlicingMode::NoTimeSlicing;
    let mut b = probe(2, 64);
    let mut queue = RuntimeProbeCaptures::new();
    queue.queue_onchanges(vec![request(&a, 60)]);
    tick(
        &mut queue,
        &scene(&[a.clone(), b.clone()]),
        RuntimeCaptureStatus::Filtering,
    );
    queue.queue_onchanges(vec![request(&a, 61)]);
    a.state.intensity = 0.0;
    b.state.intensity = 0.0;
    let disabled = scene(&[a, b]);
    let next = tick(&mut queue, &disabled, RuntimeCaptureStatus::Filtering);
    assert_eq!(next.results, [(60, 0)]);
    assert_eq!(next.starts, [1]);
    assert_eq!(
        tick(&mut queue, &disabled, RuntimeCaptureStatus::Filtering).results,
        [(61, 0)]
    );
    assert!(queue.jobs.is_empty());
}

#[test]
fn disabled_realtime_probe_captures_once_for_a_postponed_sh2_query() {
    let mut probes = [probe(1, 64), probe(2, 64)];
    for probe in &mut probes {
        probe.state.intensity = 0.0;
        probe.state.time_slicing_mode = ReflectionProbeTimeSlicingMode::NoTimeSlicing;
    }
    let scene = scene(&probes);
    let live = LiveProbes::collect(&scene, |key| key.instance_id == 2);
    let mut queue = RuntimeProbeCaptures::new();
    let mut results = Vec::new();
    queue.reconcile(&live, |_, _| RuntimeCaptureStatus::Missing, &mut results);
    let captures = queue.advance(&live, &mut results, |step, _| Ok(step.key.instance_id));
    assert_eq!(captures.len(), 1);
    assert_eq!(captures[0].targets, 2);
    assert!(results.is_empty());
    // With the raw source registered the host no longer needs another capture.
    let next = tick(&mut queue, &scene, RuntimeCaptureStatus::Filtering);
    assert!(next.turns.is_empty());
    assert!(queue.jobs.is_empty());
}

#[test]
fn missing_filter_source_restarts_the_latest_queued_request() {
    let mut a = probe(1, 64);
    a.state.r#type = ReflectionProbeType::OnChanges;
    a.state.time_slicing_mode = ReflectionProbeTimeSlicingMode::NoTimeSlicing;
    let scene = scene(&[a.clone()]);
    let mut queue = RuntimeProbeCaptures::new();
    queue.queue_onchanges(vec![request(&a, 70)]);
    tick(&mut queue, &scene, RuntimeCaptureStatus::Filtering);
    queue.queue_onchanges(vec![request(&a, 71)]);
    let next = tick(&mut queue, &scene, RuntimeCaptureStatus::Missing);
    assert_eq!(next.results, [(70, 1)]);
    assert_eq!(next.published, [(1, 2)]);
    assert_eq!(
        tick(&mut queue, &scene, RuntimeCaptureStatus::Ready).results,
        [(71, 0)]
    );
    assert!(queue.jobs.is_empty());
}
