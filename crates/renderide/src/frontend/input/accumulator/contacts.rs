//! Native touches never drive the mouse. Keep releases separate because winit
//! may recycle a FingerId before the host accepts the previous release.
use crate::shared::TouchState;
use winit::dpi::PhysicalPosition;
use winit::event::{ElementState, FingerId, Force};

#[derive(Default)]
pub(in crate::frontend::input) struct Contacts {
    next_id: i32,
    active: Vec<(FingerId, TouchState)>,
    releases: Vec<TouchState>,
    unseen: Vec<i32>,
    // A take is provisionally accepted until requeue_unsent rolls it back.
    taken: Vec<i32>,
}

impl Contacts {
    pub(in crate::frontend::input) fn update(
        &mut self,
        finger: FingerId,
        state: Option<ElementState>,
        position: Option<PhysicalPosition<f64>>,
        scale: f64,
        force: Option<Force>,
    ) {
        let index = match self.active.iter().position(|(id, _)| *id == finger) {
            Some(index) => index,
            None if state == Some(ElementState::Pressed) => {
                // Reserve space for each eventual release, even during IPC stalls.
                if self.active.len() + self.releases.len() >= 64 {
                    static FULL: std::sync::Once = std::sync::Once::new();
                    FULL.call_once(|| {
                        logger::warn!("Touch backlog full, ignoring new contacts until delivery");
                    });
                    return;
                }
                let touch_id = self.next_id;
                self.next_id = self.next_id.wrapping_add(1);
                self.unseen.push(touch_id);
                self.active.push((
                    finger,
                    TouchState {
                        touch_id,
                        is_pressing: true,
                        ..Default::default()
                    },
                ));
                static FIRST: std::sync::Once = std::sync::Once::new();
                FIRST.call_once(|| logger::info!("Input source=touch native contacts enabled"));
                self.active.len() - 1
            }
            // Ignore stale motion/up after focus loss and PointerLeft after up.
            None => return,
        };
        let touch = &mut self.active[index].1;
        if let Some(point) = position {
            let logical = point.to_logical::<f32>(scale);
            touch.position = glam::Vec2::new(logical.x, logical.y);
        }
        if state == Some(ElementState::Released) {
            self.release(index);
        } else {
            touch.pressure = force
                .map(|f| f.normalized(None) as f32)
                .filter(|f| f.is_finite())
                .unwrap_or(1.0)
                .clamp(0.0, 1.0);
        }
    }

    fn release(&mut self, index: usize) {
        let (_, touch) = self.active.remove(index);
        self.releases.push(touch);
    }

    pub(super) fn cancel_all(&mut self) {
        while !self.active.is_empty() {
            self.release(self.active.len() - 1);
        }
    }

    pub(super) fn snapshot(&mut self) -> Vec<TouchState> {
        self.taken = std::mem::take(&mut self.unseen);
        let mut touches = Vec::new();
        self.releases.retain(|touch| {
            let defer = self.taken.contains(&touch.touch_id);
            let mut sample = touch.clone();
            if !defer {
                sample.is_pressing = false;
                sample.pressure = 0.;
            } else {
                static TAP: std::sync::Once = std::sync::Once::new();
                TAP.call_once(|| {
                    logger::info!("Deferring short touch release until press delivery");
                });
            }
            touches.push(sample);
            defer
        });
        touches.extend(self.active.iter().map(|(_, t)| t.clone()));
        touches
    }

    pub(super) fn restore(&mut self, mut releases: Vec<TouchState>) {
        self.unseen.append(&mut self.taken);
        if !releases.is_empty() {
            releases.append(&mut self.releases);
            self.releases = releases;
        }
    }
}
