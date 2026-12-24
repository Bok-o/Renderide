//! Decides when the player has to jump to stay with the host.
//!
//! The host sends its position with every frame. A jump takes a while, because the decoder has to
//! start at the key frame before the target. A new jump for every message would never arrive, and
//! would keep the decoder busy even while the video is paused.

use std::time::{Duration, Instant};

use renderide_shared::VideoTextureUpdate;

/// How far the player may be off while the video plays.
const PLAYING_TOLERANCE_SECONDS: f64 = 1.0;

/// Lower limit for short videos, where half the length counts so that the next round is noticed.
const SHORT_VIDEO_TOLERANCE_SECONDS: f64 = 0.25;

/// How far the player may be off while the video is paused.
const PAUSED_TOLERANCE_SECONDS: f64 = 0.01;

/// Pause before a jump is tried again. It doubles each time.
const FIRST_RETRY: Duration = Duration::from_secs(2);

/// Longest pause before a jump is tried again.
const LAST_RETRY: Duration = Duration::from_secs(64);

/// Time that a jump gets before one to another position may replace it.
const PATIENCE: Duration = Duration::from_secs(1);

/// Longest time a jump may aim ahead of the host.
const MAX_LEAD_SECONDS: f64 = 5.0;

/// A jump that was sent to the player.
struct Jump {
    /// Host position when the jump started.
    host_seconds: f64,
    /// Whether the video was playing.
    play: bool,
    /// Time when the jump started.
    started: Instant,
    /// Pause before the same jump is tried again.
    retry: Duration,
}

/// Follows the position of the host with as few jumps as possible.
#[derive(Default)]
pub(super) struct HostFollower {
    /// Play state of the last update.
    play: bool,
    /// Last jump.
    jump: Option<Jump>,
    /// Whether the play state has changed since the last jump.
    changed: bool,
    /// Whether the player has not been looked at since the last jump.
    landing: bool,
    /// How long jumps take while the video plays. The next one aims ahead by this time.
    lead_seconds: f64,
}

impl HostFollower {
    /// Returns the position to jump to when the player is too far away from the host.
    ///
    /// `player_seconds` is `None` while the player is still busy with the last jump.
    pub(super) fn next_jump(
        &mut self,
        update: &VideoTextureUpdate,
        player_seconds: Option<f64>,
        length_seconds: f64,
        now: Instant,
    ) -> Option<f64> {
        if update.play != self.play {
            self.play = update.play;
            self.changed = true;
        }
        let host_seconds = update.position;
        let tolerance = if self.play {
            (length_seconds / 2.0).clamp(SHORT_VIDEO_TOLERANCE_SECONDS, PLAYING_TOLERANCE_SECONDS)
        } else {
            PAUSED_TOLERANCE_SECONDS
        };
        let mut retry = FIRST_RETRY;

        if let Some(player_seconds) = player_seconds {
            let behind = host_seconds - player_seconds;
            if std::mem::take(&mut self.landing)
                && self.play
                && self.jump.as_ref().is_some_and(|jump| jump.play)
            {
                self.lead_seconds = (self.lead_seconds + behind).clamp(0.0, MAX_LEAD_SECONDS);
            }
            if behind.abs() <= tolerance {
                return None;
            }
            if let Some(jump) = &self.jump
                && !self.changed
                && self.is_expected(jump, host_seconds, tolerance, now)
            {
                // The last jump missed. A paused picture stays as it is.
                if !self.play || now.saturating_duration_since(jump.started) < jump.retry {
                    return None;
                }
                retry = (jump.retry * 2).min(LAST_RETRY);
            }
        } else {
            let jump = self.jump.as_ref()?;
            if now.saturating_duration_since(jump.started) < PATIENCE
                || self.is_expected(jump, host_seconds, tolerance, now)
            {
                return None;
            }
        }

        self.jump = Some(Jump {
            host_seconds,
            play: self.play,
            started: now,
            retry,
        });
        self.changed = false;
        self.landing = true;
        Some(if self.play {
            host_seconds + self.lead_seconds
        } else {
            host_seconds
        })
    }

    /// Whether the host is where it had to be if it only went on since `jump`.
    fn is_expected(&self, jump: &Jump, host_seconds: f64, tolerance: f64, now: Instant) -> bool {
        let expected = if self.play {
            jump.host_seconds + now.saturating_duration_since(jump.started).as_secs_f64()
        } else {
            jump.host_seconds
        };
        (host_seconds - expected).abs() <= tolerance
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A video of the given length whose jumps take `cost` seconds and miss by `miss` seconds.
    struct Bench {
        follower: HostFollower,
        start: Instant,
        time: f64,
        length: f64,
        cost: f64,
        miss: f64,
        play: bool,
        host: f64,
        player: f64,
        busy_until: f64,
        jumps: Vec<f64>,
    }

    impl Bench {
        fn new(length: f64, cost: f64, miss: f64) -> Self {
            Self {
                follower: HostFollower::default(),
                start: Instant::now(),
                time: 0.0,
                length,
                cost,
                miss,
                play: true,
                host: 0.0,
                player: 0.0,
                busy_until: 0.0,
                jumps: Vec::new(),
            }
        }

        /// Sends 60 updates a second, like the host.
        fn run(&mut self, seconds: f64) {
            for _ in 0..(seconds * 60.0).round() as u32 {
                self.time += 1.0 / 60.0;
                let busy = self.time < self.busy_until;
                if self.play {
                    self.host = (self.host + 1.0 / 60.0) % self.length;
                    if !busy {
                        self.player = (self.player + 1.0 / 60.0).min(self.length);
                    }
                }
                let update = VideoTextureUpdate {
                    position: self.host,
                    play: self.play,
                    ..VideoTextureUpdate::default()
                };
                let now = self.start + Duration::from_secs_f64(self.time);
                let player = (!busy).then_some(self.player);
                if let Some(target) = self.follower.next_jump(&update, player, self.length, now) {
                    self.jumps.push(target);
                    self.player = target - self.miss;
                    self.busy_until = self.time + self.cost;
                }
            }
        }
    }

    #[test]
    fn one_jump_is_enough_when_it_is_quick() {
        let mut bench = Bench::new(60.0, 0.3, 0.0);
        bench.run(2.0);
        assert!(bench.jumps.is_empty());

        bench.host = 30.0;
        bench.run(10.0);
        assert_eq!(bench.jumps.len(), 1);
        assert!((bench.host - bench.player).abs() < 0.5);
    }

    #[test]
    fn a_slow_jump_is_corrected_once() {
        let mut bench = Bench::new(600.0, 3.0, 0.0);
        bench.host = 100.0;
        bench.run(60.0);

        assert_eq!(bench.jumps.len(), 2);
        assert!((bench.host - bench.player).abs() < 0.1);
    }

    #[test]
    fn jumps_that_never_arrive_become_rare() {
        let mut bench = Bench::new(600.0, 0.1, 20.0);
        bench.host = 100.0;
        bench.run(60.0);
        assert!(bench.jumps.len() <= 6, "{:?}", bench.jumps);
    }

    #[test]
    fn a_hanging_jump_is_replaced_when_the_host_goes_elsewhere() {
        let mut bench = Bench::new(600.0, 30.0, 0.0);
        bench.host = 100.0;
        bench.run(5.0);
        assert_eq!(bench.jumps.len(), 1);

        bench.host = 300.0;
        bench.run(5.0);
        assert_eq!(bench.jumps.len(), 2);
        assert!((bench.jumps[1] - 300.0).abs() < 0.1);
    }

    #[test]
    fn the_picture_follows_while_a_paused_video_is_scrubbed() {
        let mut bench = Bench::new(600.0, 0.2, 0.0);
        bench.play = false;
        for step in 0..120 {
            bench.host = 100.0 + f64::from(step);
            bench.run(1.0 / 60.0);
        }
        assert!((8..=12).contains(&bench.jumps.len()), "{:?}", bench.jumps);

        bench.run(1.0);
        assert!((bench.player - bench.host).abs() < 1e-9);
    }

    #[test]
    fn a_paused_video_jumps_once_for_each_position() {
        let mut bench = Bench::new(60.0, 0.3, 4.0);
        bench.play = false;
        bench.host = 21.5;
        bench.run(5.0);
        assert_eq!(bench.jumps, [21.5]);

        bench.host = 40.0;
        bench.run(5.0);
        assert_eq!(bench.jumps, [21.5, 40.0]);
    }

    #[test]
    fn a_second_pause_at_the_same_position_jumps_again() {
        let mut bench = Bench::new(60.0, 0.0, 0.0);
        for _ in 0..2 {
            bench.play = true;
            bench.run(0.5);
            bench.play = false;
            bench.host = 21.5;
            bench.run(0.5);
            assert!((bench.player - 21.5).abs() < 1e-9);
        }
    }

    #[test]
    fn a_paused_video_goes_on_without_a_jump() {
        let mut bench = Bench::new(60.0, 0.3, 0.0);
        bench.play = false;
        bench.host = 21.5;
        bench.run(2.0);
        bench.play = true;
        bench.run(10.0);
        assert_eq!(bench.jumps, [21.5]);
    }

    #[test]
    fn short_videos_start_again_with_every_round() {
        for length in [0.8, 1.5, 6.0] {
            let mut bench = Bench::new(length, 0.03, 0.0);
            bench.run(length * 5.0 + 0.2);
            assert_eq!(bench.jumps.len(), 5, "{length} s: {:?}", bench.jumps);
        }
    }
}
