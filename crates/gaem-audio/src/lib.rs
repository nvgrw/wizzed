//! Pure Rust procedural 8-bit chiptune audio synthesizer for GAEM.
//!
//! Zero web dependencies and zero external audio asset files. Renders mono `f32`
//! PCM samples in `[-1.0, 1.0]`, suitable for both browser Web Audio bridges and
//! native backends (`cpal` / `rodio`).

pub mod bgm;
pub mod osc;
pub mod sfx;

use gaem_proto::{ChannelKind, SimEvent};

use crate::bgm::{BgmMode, BgmSequencer};
use crate::osc::{soft_limit, DcBlocker};
use crate::sfx::SfxEngine;

/// Procedural 8-bit audio engine combining SFX, continuous spell channels, and BGM.
pub struct AudioEngine {
    sample_rate: f32,
    muted: bool,
    sfx: SfxEngine,
    bgm: BgmSequencer,
    dc_blocker: DcBlocker,
}

impl AudioEngine {
    /// Create a new procedural 8-bit audio engine targeting `sample_rate` Hz (e.g. `44100.0` or `48000.0`).
    pub fn new(sample_rate: f32) -> Self {
        let safe_sr = if sample_rate.is_finite() && sample_rate >= 8000.0 {
            sample_rate
        } else {
            44100.0
        };
        Self {
            sample_rate: safe_sr,
            muted: false,
            sfx: SfxEngine::new(),
            bgm: BgmSequencer::new(),
            dc_blocker: DcBlocker::default(),
        }
    }

    /// Mute or unmute all audio output. When muted, `render_samples` outputs strict `0.0`.
    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
    }

    /// Enable or disable the procedural Midnight Crypt background music.
    pub fn set_bgm_enabled(&mut self, enabled: bool) {
        self.bgm.set_enabled(enabled);
    }

    /// Update the BGM musical intensity for Hub/Puzzle, Combat, or Reliquary Lich Boss rooms.
    pub fn set_in_combat(&mut self, in_combat: bool, is_boss: bool) {
        let mode = if is_boss {
            BgmMode::Boss
        } else if in_combat {
            BgmMode::Combat
        } else {
            BgmMode::CryptCalm
        };
        self.bgm.set_mode(mode);
    }

    /// Trigger retro 8-bit SFX for simulation events relative to the listener's world position.
    pub fn process_events(&mut self, events: &[SimEvent], listener_x: f32, listener_y: f32) {
        self.sfx.process_events(events, listener_x, listener_y);
    }

    /// Set or clear the continuous held spell-channel sound (`ShockBeam`, `CryoBeam`, `Flamethrower`).
    pub fn set_channel_sound(&mut self, kind: Option<ChannelKind>) {
        self.sfx.set_channel_sound(kind);
    }

    /// Render mono `f32` PCM samples in `[-1.0, 1.0]` into `out`, with DC blocking and soft limiting.
    pub fn render_samples(&mut self, out: &mut [f32]) {
        let sr = self.sample_rate;
        if self.muted {
            // Fast-path muted output: skip all BGM/SFX per-sample synthesis, expire stale SFX
            // timers in O(voices), reset DC blocker so unmuting never clicks, and write strict 0.0.
            self.sfx.advance_muted(out.len(), sr);
            self.dc_blocker.reset();
            out.fill(0.0);
            return;
        }

        for sample in out.iter_mut() {
            let mixed = self.sfx.next_sample(sr) + self.bgm.next_sample(sr);
            let centered = self.dc_blocker.process(mixed);
            *sample = soft_limit(centered);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gaem_proto::{CastMode, Element, RelicKind};

    fn peak_abs(buf: &[f32]) -> f32 {
        buf.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()))
    }

    fn assert_bounded(buf: &[f32]) {
        for (i, &s) in buf.iter().enumerate() {
            assert!(s.is_finite(), "sample {i} is not finite: {s}");
            assert!(
                (-1.0..=1.0).contains(&s),
                "sample {i} out of [-1.0, 1.0]: {s}"
            );
        }
    }

    #[test]
    fn muted_produces_strict_silence() {
        let mut engine = AudioEngine::new(44100.0);
        engine.set_bgm_enabled(true);
        engine.set_channel_sound(Some(ChannelKind::Flamethrower));
        engine.process_events(
            &[SimEvent::Explosion {
                x: 0.0,
                y: 0.0,
                radius: 3.0,
                element: Element::Fire,
            }],
            0.0,
            0.0,
        );
        engine.set_muted(true);

        let mut buf = vec![0.5; 2048];
        engine.render_samples(&mut buf);
        assert!(buf.iter().all(|&s| s == 0.0), "muted output must be strict 0.0");
    }

    #[test]
    fn bgm_produces_bounded_non_silent_audio_across_all_modes() {
        let mut engine = AudioEngine::new(44100.0);
        engine.set_bgm_enabled(true);

        let mut buf = vec![0.0; 4096];
        for &(in_combat, is_boss) in &[(false, false), (true, false), (true, true)] {
            engine.set_in_combat(in_combat, is_boss);
            // Render enough samples to cross any mode transition fade.
            engine.render_samples(&mut buf);
            engine.render_samples(&mut buf);
            assert_bounded(&buf);
            let peak = peak_abs(&buf);
            assert!(
                peak > 0.02,
                "BGM mode ({in_combat}, {is_boss}) should produce audible signal, peak={peak}"
            );
        }
    }

    #[test]
    fn sfx_events_produce_bounded_non_silent_audio() {
        let events = vec![
            SimEvent::SpellCast {
                x: 1.0,
                y: 1.0,
                elements: vec![Element::Fire, Element::Ice, Element::Shock],
                mode: CastMode::AoE,
                chant: "Test!".into(),
                player_id: 1,
            },
            SimEvent::Explosion {
                x: 2.0,
                y: 1.0,
                radius: 2.5,
                element: Element::Fire,
            },
            SimEvent::PrismShatter {
                x: 1.0,
                y: 2.0,
                thermal: true,
            },
            SimEvent::BoneCremate {
                x: 0.0,
                y: 0.0,
                sabotage: true,
            },
            SimEvent::HitImpact {
                x: 0.5,
                y: 0.5,
                amount: 35.0,
                friendly_fire: true,
                heavy: true,
            },
            SimEvent::BeamCross { x: 1.0, y: 0.0 },
            SimEvent::SelfFreezeBowl { x: 0.0, y: 1.0 },
            SimEvent::BoulderCrush { x: 2.0, y: 2.0 },
            SimEvent::DoorOpened { x: 3.0, y: 0.0 },
            SimEvent::SecretFound { x: 3.0, y: 1.0 },
            SimEvent::PlayerDown {
                player_id: 1,
                killer_name: "Lich".into(),
                friendly_fire: false,
                epitaph: "Crisped".into(),
            },
            SimEvent::PlayerRevived { player_id: 1 },
            SimEvent::RelicPicked {
                player_id: 1,
                relic: RelicKind::SteamDetonator,
            },
            SimEvent::BossWardBreak {
                x: 0.0,
                y: 0.0,
                phase: 2,
            },
            SimEvent::RunStarted { seed: 42, floor: 1 },
            SimEvent::RunVictory {
                floor: 3,
                clear_secs: 120.0,
            },
        ];

        for event in events {
            let mut engine = AudioEngine::new(48000.0);
            engine.set_bgm_enabled(false);
            // Flush BGM disable ramp.
            let mut flush = vec![0.0; 4096];
            engine.render_samples(&mut flush);

            engine.process_events(&[event.clone()], 0.0, 0.0);
            let mut buf = vec![0.0; 8192];
            engine.render_samples(&mut buf);
            assert_bounded(&buf);
            let peak = peak_abs(&buf);
            assert!(
                peak > 0.02,
                "event {event:?} produced silent audio (peak={peak})"
            );
        }
    }

    #[test]
    fn channel_loops_and_dense_mix_stay_strictly_bounded() {
        let mut engine = AudioEngine::new(44100.0);
        engine.set_bgm_enabled(false);
        let mut flush = vec![0.0; 4096];
        engine.render_samples(&mut flush);

        let mut buf = vec![0.0; 4096];
        for kind in [
            ChannelKind::ShockBeam,
            ChannelKind::CryoBeam,
            ChannelKind::Flamethrower,
        ] {
            engine.set_channel_sound(Some(kind));
            engine.render_samples(&mut buf);
            assert_bounded(&buf);
            assert!(
                peak_abs(&buf) > 0.02,
                "channel {kind:?} should produce audible audio"
            );
        }

        // Pile on many simultaneous explosions + BGM + channel to stress the soft limiter.
        engine.set_bgm_enabled(true);
        engine.set_in_combat(true, true);
        let burst: Vec<SimEvent> = (0..16)
            .map(|_| SimEvent::Explosion {
                x: 0.0,
                y: 0.0,
                radius: 4.0,
                element: Element::Shock,
            })
            .collect();
        engine.process_events(&burst, 0.0, 0.0);
        engine.render_samples(&mut buf);
        assert_bounded(&buf);
    }
}
