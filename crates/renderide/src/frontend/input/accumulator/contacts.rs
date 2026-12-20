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
                let touch_id = self.next_id;
                self.next_id = self.next_id.wrapping_add(1);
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
        let (_, mut touch) = self.active.remove(index);
        touch.is_pressing = false;
        touch.pressure = 0.0;
        self.releases.push(touch);
    }

    pub(super) fn cancel_all(&mut self) {
        while !self.active.is_empty() {
            self.release(self.active.len() - 1);
        }
    }

    pub(super) fn snapshot(&mut self) -> Vec<TouchState> {
        let mut touches = std::mem::take(&mut self.releases);
        touches.extend(self.active.iter().map(|(_, t)| t.clone()));
        touches
    }

    pub(super) fn restore(&mut self, mut releases: Vec<TouchState>) {
        if !releases.is_empty() {
            releases.append(&mut self.releases);
            self.releases = releases;
        }
    }
}
