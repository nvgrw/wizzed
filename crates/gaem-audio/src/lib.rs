//! Pure Rust procedural stereo 8-bit chiptune audio synthesizer for GAEM.
//!
//! Zero web dependencies, zero external audio asset files, and 100% allocation-free
//! during rendering. Renders interleaved stereo `[L0, R0, ...]` or downmixed mono
//! `f32` PCM samples with PolyBLEP pulse anti-aliasing, constant-power narrow stereo
//! panning, beat/bar-quantized BGM transitions, SFX->BGM ducking, and a true 3ms
//! lookahead peak limiter (`<= 0.96`).

pub mod bgm;
pub mod osc;
pub mod sfx;

use gaem_proto::{ChannelKind, SimEvent};

pub use crate::bgm::{BgmMode, BgmSequencer};
pub use crate::osc::{constant_power_pan, flush_denormal, LookaheadLimiter, LIMITER_CEILING};
pub use crate::sfx::{distance_attenuation, event_to_sfx, sfx_id, spatial_pan, SfxEngine};

use crate::osc::StereoDcBlocker;

/// Procedural stereo 8-bit audio engine combining SFX, continuous spell channels, BGM,
/// SFX->BGM ducking, stereo DC blocking, and a 3ms lookahead peak limiter.
pub struct AudioEngine {
    sample_rate: f32,
    muted: bool,
    mute_env: f32,
    mute_ramp_alpha: f32,
    has_rendered_audio: bool,
    sfx_enabled: bool,
    sfx_master_env: f32,
    sfx_ramp_alpha: f32,
    sfx: SfxEngine,
    bgm: BgmSequencer,
    // SFX -> BGM envelope-follower ducking (~4.5 dB under loud SFX).
    duck_env: f32,
    duck_atk_alpha: f32,
    duck_rel_alpha: f32,
    dc_blocker: StereoDcBlocker,
    limiter: LookaheadLimiter,
}

impl AudioEngine {
    /// Create a new procedural stereo 8-bit audio engine targeting `sample_rate` Hz (e.g. `44100.0` or `48000.0`).
    pub fn new(sample_rate: f32) -> Self {
        let safe_sr = if sample_rate.is_finite() && sample_rate >= 8000.0 {
            sample_rate
        } else {
            44100.0
        };
        let mut engine = Self {
            sample_rate: safe_sr,
            muted: false,
            mute_env: 1.0,
            mute_ramp_alpha: 0.01,
            has_rendered_audio: false,
            sfx_enabled: true,
            sfx_master_env: 1.0,
            sfx_ramp_alpha: 0.01,
            sfx: SfxEngine::new(safe_sr),
            bgm: BgmSequencer::new(safe_sr),
            duck_env: 0.0,
            duck_atk_alpha: 0.005,
            duck_rel_alpha: 0.0002,
            dc_blocker: StereoDcBlocker::new(safe_sr),
            limiter: LookaheadLimiter::new(safe_sr),
        };
        engine.recompute_bus_rates();
        engine
    }

    /// Recompute exact BGM tempo/step length, envelopes, filters, ducking, and 3ms lookahead
    /// for a new sample rate (e.g. switching between 44.1kHz and 48kHz on iPhone) without
    /// losing musical or toggle state.
    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let safe_sr = if sample_rate.is_finite() && sample_rate >= 8000.0 {
            sample_rate
        } else {
            44100.0
        };
        if (safe_sr - self.sample_rate).abs() < 0.5 {
            return;
        }
        self.sample_rate = safe_sr;
        self.bgm.set_sample_rate(safe_sr);
        self.sfx.set_sample_rate(safe_sr);
        self.dc_blocker.set_sample_rate(safe_sr);
        self.limiter.set_sample_rate(safe_sr);
        self.recompute_bus_rates();
    }

    fn recompute_bus_rates(&mut self) {
        // Clickless ~8ms ramp (tau = 2.5ms -> >96% settled in 8ms) for mute & SFX toggles.
        let ramp_alpha = (1.0 - (-1.0 / (0.0025 * self.sample_rate)).exp()).clamp(0.001, 1.0);
        self.sfx_ramp_alpha = ramp_alpha;
        self.mute_ramp_alpha = ramp_alpha;
        // Fast ~5ms attack, ~180ms release for musical SFX -> BGM ducking.
        self.duck_atk_alpha = (1.0 - (-1.0 / (0.005 * self.sample_rate)).exp()).clamp(0.001, 1.0);
        self.duck_rel_alpha = (1.0 - (-1.0 / (0.180 * self.sample_rate)).exp()).clamp(0.00005, 0.2);
    }

    /// Mute or unmute all audio output. Clicklessly ramps over ~8ms when live audio is playing,
    /// and outputs strict `0.0` once muted.
    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        if muted && !self.has_rendered_audio {
            self.mute_env = 0.0;
        }
    }

    /// Select active biome (`0=HighlandRuins, 1=AutumnSanctuary, 2=MidnightCrypt, 3=ObsidianCitadel`)
    /// and deterministic procedural composer seed.
    pub fn set_biome(&mut self, biome: u8, seed: u32) {
        self.bgm.set_biome(biome, seed);
    }

    /// Enable or disable the procedural Midnight Crypt background music.
    pub fn set_bgm_enabled(&mut self, enabled: bool) {
        self.bgm.set_enabled(enabled);
    }

    /// Enable or disable SFX + spell channel output independently of BGM.
    pub fn set_sfx_enabled(&mut self, enabled: bool) {
        self.sfx_enabled = enabled;
    }

    /// Set BGM mode directly (`CryptCalm`, `Combat`, or `Boss`).
    pub fn set_bgm_mode(&mut self, mode: BgmMode) {
        self.bgm.set_mode(mode);
    }

    /// Update the BGM musical mode for Hub/Puzzle, Combat, or Reliquary Lich Boss rooms.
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

    /// Layer extra arpeggio and percussion density during chaotic fights.
    pub fn set_bgm_intensity(&mut self, active_enemies: u8) {
        self.bgm.set_intensity(active_enemies);
    }

    /// Current active BGM mode (useful for telemetry and transition tests).
    pub fn current_bgm_mode(&self) -> BgmMode {
        self.bgm.current_mode()
    }

    /// Current 16th-note step index in the active BGM pattern.
    pub fn current_bgm_step(&self) -> usize {
        self.bgm.step_index()
    }

    /// Trigger retro 8-bit stereo SFX for simulation events relative to the listener's position.
    pub fn process_events(&mut self, events: &[SimEvent], listener_x: f32, listener_y: f32) {
        self.sfx.process_events(events, listener_x, listener_y);
    }

    /// Trigger a single spatialized SFX by numeric `sfx_id` (zero-allocation AudioWorklet path).
    pub fn trigger_sfx_id(&mut self, id: u32, gain: f32, pan: f32, pitch: f32) {
        self.sfx.trigger_sfx_id(id, gain, pan, pitch);
    }

    /// Set or clear the continuous held spell-channel sound (`ShockBeam`, `CryoBeam`, `Flamethrower`).
    pub fn set_channel_sound(&mut self, kind: Option<ChannelKind>) {
        self.sfx.set_channel_sound(kind);
    }

    /// Set continuous beam channel audio with stereo pan (`kind`: `0=Shock`, `1=Cryo`, `2=Flame`).
    pub fn set_beam_audio(&mut self, active: bool, kind: u32, pan: f32) {
        self.sfx.set_beam_audio(active, kind, pan);
    }

    /// Silence active SFX voices, beams, DC blocker, and limiter cleanly (e.g. on iOS resume)
    /// without losing BGM mode or enable configuration, ramping new SFX back in clicklessly (~8ms).
    pub fn reset_sfx(&mut self) {
        self.sfx.reset();
        self.sfx_master_env = 0.0;
        self.duck_env = 0.0;
        self.dc_blocker.reset();
        self.limiter.reset();
    }

    /// Render interleaved stereo `f32` PCM samples `[L0, R0, L1, R1, ...]` in `[-0.96, 0.96]`.
    /// 100% allocation-free.
    pub fn render_stereo(&mut self, out_interleaved: &mut [f32]) {
        let frames = out_interleaved.len() / 2;
        if self.muted && self.mute_env <= 1.0e-5 {
            self.mute_env = 0.0;
            self.sfx.advance_muted(frames);
            self.duck_env = 0.0;
            self.dc_blocker.reset();
            self.limiter.reset();
            out_interleaved.fill(0.0);
            return;
        }

        let target_sfx = if self.sfx_enabled { 1.0 } else { 0.0 };
        let target_mute = if self.muted { 0.0 } else { 1.0 };

        for i in 0..frames {
            self.mute_env = flush_denormal(
                self.mute_env + (target_mute - self.mute_env) * self.mute_ramp_alpha,
            );
            if self.muted && self.mute_env <= 1.0e-5 {
                self.mute_env = 0.0;
                let rem = frames - i;
                self.sfx.advance_muted(rem);
                self.duck_env = 0.0;
                self.dc_blocker.reset();
                self.limiter.reset();
                out_interleaved[i * 2..frames * 2].fill(0.0);
                return;
            }

            self.sfx_master_env = flush_denormal(
                self.sfx_master_env + (target_sfx - self.sfx_master_env) * self.sfx_ramp_alpha,
            );

            let (raw_sfx_l, raw_sfx_r) = self.sfx.next_stereo();
            let sfx_l = raw_sfx_l * self.sfx_master_env;
            let sfx_r = raw_sfx_r * self.sfx_master_env;
            let (bgm_l, bgm_r) = self.bgm.next_stereo();

            // SFX -> BGM envelope-follower ducking (~4.7 dB max reduction under loud SFX).
            let sfx_peak = sfx_l.abs().max(sfx_r.abs());
            let duck_alpha = if sfx_peak > self.duck_env {
                self.duck_atk_alpha
            } else {
                self.duck_rel_alpha
            };
            self.duck_env = flush_denormal(self.duck_env + (sfx_peak - self.duck_env) * duck_alpha);
            let duck_depth = ((self.duck_env - 0.10) * 1.4).clamp(0.0, 1.0);
            let bgm_duck_gain = 1.0 - 0.42 * duck_depth; // down to 0.58 (~-4.7 dB)

            let mix_l = (sfx_l + bgm_l * bgm_duck_gain) * self.mute_env;
            let mix_r = (sfx_r + bgm_r * bgm_duck_gain) * self.mute_env;

            let (dc_l, dc_r) = self.dc_blocker.process(mix_l, mix_r);
            let (lim_l, lim_r) = self.limiter.process(dc_l, dc_r);
            let out_l = flush_denormal(lim_l);
            let out_r = flush_denormal(lim_r);
            if out_l.abs() > 1.0e-6 || out_r.abs() > 1.0e-6 {
                self.has_rendered_audio = true;
            }

            out_interleaved[i * 2] = out_l;
            out_interleaved[i * 2 + 1] = out_r;
        }
    }

    /// Render mono `f32` PCM samples in `[-1.0, 1.0]` as a zero-allocation stereo downmix wrapper.
    pub fn render_samples(&mut self, out: &mut [f32]) {
        if self.muted && self.mute_env <= 1.0e-5 {
            self.mute_env = 0.0;
            self.sfx.advance_muted(out.len());
            self.duck_env = 0.0;
            self.dc_blocker.reset();
            self.limiter.reset();
            out.fill(0.0);
            return;
        }

        let mut stereo_chunk = [0.0_f32; 512]; // 256 stereo frames on stack
        let mut offset = 0;
        while offset < out.len() {
            let chunk_frames = (out.len() - offset).min(256);
            self.render_stereo(&mut stereo_chunk[..chunk_frames * 2]);
            for i in 0..chunk_frames {
                out[offset + i] = 0.5 * (stereo_chunk[i * 2] + stereo_chunk[i * 2 + 1]);
            }
            offset += chunk_frames;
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
        assert!(
            buf.iter().all(|&s| s == 0.0),
            "muted mono output must be strict 0.0"
        );

        let mut stereo = vec![0.5; 1024];
        engine.render_stereo(&mut stereo);
        assert!(
            stereo.iter().all(|&s| s == 0.0),
            "muted stereo output must be strict 0.0"
        );
    }

    #[test]
    fn bgm_produces_bounded_non_silent_audio_across_all_modes() {
        let mut engine = AudioEngine::new(44100.0);
        engine.set_bgm_enabled(true);

        let mut buf = vec![0.0; 4096];
        for &(in_combat, is_boss) in &[(false, false), (true, false), (true, true)] {
            engine.set_in_combat(in_combat, is_boss);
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
            let mut flush = vec![0.0; 4096];
            engine.render_samples(&mut flush);

            engine.process_events(&[event.clone()], 0.0, 0.0);
            let mut buf = vec![0.0; 8192];
            engine.render_samples(&mut buf);
            assert_bounded(&buf);
            let peak = peak_abs(&buf);
            assert!(
                peak > 0.015,
                "event {event:?} produced silent audio (peak={peak})"
            );
        }
    }

    #[test]
    fn tempo_and_pitch_parity_44100_vs_48000() {
        // 1. Exact tempo parity: after 2.5 seconds of BGM, both 44.1kHz and 48kHz must sit on
        //    the exact same 16th-note step index.
        let mut e44 = AudioEngine::new(44100.0);
        let mut e48 = AudioEngine::new(48000.0);
        let mut buf44 = vec![0.0; (44100.0 * 2.5) as usize * 2];
        let mut buf48 = vec![0.0; (48000.0 * 2.5) as usize * 2];
        e44.render_stereo(&mut buf44);
        e48.render_stereo(&mut buf48);
        assert_eq!(
            e44.current_bgm_step(),
            e48.current_bgm_step(),
            "44.1kHz and 48kHz BGM step index must match after identical wall-clock duration"
        );

        // 2. Exact oscillator pitch parity: 440Hz PolyBLEP pulse produces identical zero-crossing
        //    frequency over 0.25s at both 44.1kHz and 48kHz.
        let count_crossings = |sr: f32| -> usize {
            let mut osc = crate::osc::NesOsc::new(0x1234);
            let n = (sr * 0.25) as usize;
            let mut prev = 0.0_f32;
            let mut crossings = 0usize;
            for _ in 0..n {
                let s = osc.next_sample(
                    crate::osc::Waveform::Pulse(crate::osc::DutyCycle::D50),
                    440.0,
                    sr,
                );
                if prev <= 0.0 && s > 0.0 {
                    crossings += 1;
                }
                prev = s;
            }
            crossings
        };
        let c44 = count_crossings(44100.0);
        let c48 = count_crossings(48000.0);
        assert!(
            (c44 as i32 - 110).abs() <= 1 && (c48 as i32 - 110).abs() <= 1,
            "440Hz over 0.25s should have ~110 rising crossings (44.1k={c44}, 48k={c48})"
        );
    }

    #[test]
    fn stereo_pan_lr_energy_balance_and_boss_center() {
        let measure_lr = |pan: f32| -> (f32, f32) {
            let mut engine = AudioEngine::new(48000.0);
            engine.set_bgm_enabled(false);
            let mut flush = vec![0.0; 4096];
            engine.render_stereo(&mut flush);

            engine.trigger_sfx_id(sfx_id::SPELL_ICE, 1.0, pan, 1.0);
            let mut out = vec![0.0; 4096 * 2];
            engine.render_stereo(&mut out);
            assert_bounded(&out);

            let mut e_l = 0.0_f32;
            let mut e_r = 0.0_f32;
            for i in 0..4096 {
                e_l += out[i * 2] * out[i * 2];
                e_r += out[i * 2 + 1] * out[i * 2 + 1];
            }
            (e_l, e_r)
        };

        let (ll, lr) = measure_lr(-0.55);
        assert!(ll > lr * 2.5, "pan left (-0.55) must concentrate energy on L: L={ll}, R={lr}");

        let (rl, rr) = measure_lr(0.55);
        assert!(rr > rl * 2.5, "pan right (+0.55) must concentrate energy on R: L={rl}, R={rr}");

        let (cl, cr) = measure_lr(0.0);
        assert!(
            (cl - cr).abs() < (cl + cr) * 0.01,
            "center pan (0.0) must be balanced: L={cl}, R={cr}"
        );

        // Verify boss events strictly map to pan == 0.0 regardless of camera position.
        let boss_ev = SimEvent::BossWardBreak {
            x: 25.0,
            y: 4.0,
            phase: 2,
        };
        let (_, _, pan, _) = event_to_sfx(&boss_ev, 0.0, 0.0).expect("boss event maps to sfx");
        assert_eq!(pan, 0.0, "BossWardBreak must always be centered (pan = 0.0)");

        // Audible off-center X offset clamps cleanly within +/-0.55.
        let right_ev = SimEvent::Explosion {
            x: 12.0,
            y: 0.0,
            radius: 2.0,
            element: Element::Fire,
        };
        let (_, _, right_pan, _) = event_to_sfx(&right_ev, 0.0, 0.0).unwrap();
        assert!((right_pan - 0.55).abs() < 1e-6);

        // Far-away positional explosion (> 22 tiles) is attenuated to silent (None).
        let far_ev = SimEvent::Explosion {
            x: 40.0,
            y: 0.0,
            radius: 2.0,
            element: Element::Fire,
        };
        assert!(event_to_sfx(&far_ev, 0.0, 0.0).is_none());
    }

    #[test]
    fn lookahead_limiter_holds_ceiling_under_20_simultaneous_explosions() {
        let mut engine = AudioEngine::new(48000.0);
        engine.set_bgm_enabled(true);
        engine.set_in_combat(true, true);
        engine.set_bgm_intensity(8);
        engine.set_beam_audio(true, 0, 0.3);

        // Trigger 20 simultaneous max-gain explosions directly via trigger_sfx_id and events.
        for i in 0..20 {
            let pan = ((i as f32 / 19.0) * 2.0 - 1.0) * 0.55;
            engine.trigger_sfx_id(sfx_id::EXPLOSION_SHOCK + (i % 4), 1.5, pan, 1.0);
            engine.process_events(
                &[SimEvent::Explosion {
                    x: pan * 10.0,
                    y: 0.0,
                    radius: 4.0,
                    element: Element::Fire,
                }],
                0.0,
                0.0,
            );
        }

        let mut stereo = vec![0.0; 16384 * 2];
        engine.render_stereo(&mut stereo);
        assert_bounded(&stereo);
        let peak = peak_abs(&stereo);
        assert!(
            peak <= LIMITER_CEILING + 1e-5,
            "lookahead limiter must hold ceiling <= {LIMITER_CEILING}, got peak={peak}"
        );
        assert!(peak > 0.25, "dense combat mix should still be punchy, peak={peak}");
    }

    #[test]
    fn bgm_beat_and_bar_transition_quantization_with_hysteresis() {
        let sr = 48000.0;
        let mut engine = AudioEngine::new(sr);
        engine.set_bgm_enabled(true);

        // Advance slightly into beat 1 of CryptCalm (104 BPM -> 1 beat = 0.577s, 1 bar = 2.308s).
        let mut chunk = vec![0.0; 512 * 2];
        engine.render_stereo(&mut chunk);
        assert_eq!(engine.current_bgm_mode(), BgmMode::CryptCalm);

        // Request Calm -> Combat: should snap at the next BEAT (< 0.65s), well before a full bar.
        engine.set_in_combat(true, false);
        let mut frames_until_combat = 0usize;
        for _ in 0..100 {
            engine.render_stereo(&mut chunk);
            frames_until_combat += 512;
            if engine.current_bgm_mode() == BgmMode::Combat {
                break;
            }
        }
        assert_eq!(
            engine.current_bgm_mode(),
            BgmMode::Combat,
            "Calm -> Combat must transition"
        );
        let secs_to_combat = frames_until_combat as f32 / sr;
        assert!(
            secs_to_combat < 0.70,
            "Calm -> Combat should quantize to next beat (< 0.70s), took {secs_to_combat:.3}s"
        );

        // Request Combat -> Calm: must HOLD Combat during ~3.5s hysteresis, then swap on a bar.
        engine.set_in_combat(false, false);
        let mut hold_buf = vec![0.0; (sr * 2.5) as usize * 2];
        engine.render_stereo(&mut hold_buf);
        assert_eq!(
            engine.current_bgm_mode(),
            BgmMode::Combat,
            "Combat -> Calm must respect 3.5s hysteresis (still Combat at 2.5s)"
        );

        // Render another 3.0s (past 3.5s hysteresis + at most 1 Combat bar ~1.64s) -> must reach CryptCalm.
        let mut finish_buf = vec![0.0; (sr * 3.0) as usize * 2];
        engine.render_stereo(&mut finish_buf);
        assert_eq!(
            engine.current_bgm_mode(),
            BgmMode::CryptCalm,
            "Combat -> Calm must complete after hysteresis + bar boundary"
        );

        // Request -> Boss: swaps cleanly on bar boundary.
        engine.set_in_combat(true, true);
        let mut boss_buf = vec![0.0; (sr * 2.6) as usize * 2];
        engine.render_stereo(&mut boss_buf);
        assert_eq!(
            engine.current_bgm_mode(),
            BgmMode::Boss,
            "Calm -> Boss must transition cleanly on bar boundary"
        );
    }

    #[test]
    fn reset_sfx_silences_active_sfx_without_losing_bgm_config() {
        let mut engine = AudioEngine::new(48000.0);
        engine.set_bgm_enabled(false);
        let mut flush = vec![0.0; 4096 * 2];
        engine.render_stereo(&mut flush);

        engine.set_beam_audio(true, 2, 0.25);
        engine.trigger_sfx_id(sfx_id::EXPLOSION_FIRE, 1.0, 0.0, 1.0);
        let mut loud = vec![0.0; 1024 * 2];
        engine.render_stereo(&mut loud);
        assert!(peak_abs(&loud) > 0.05);

        engine.reset_sfx();
        let mut quiet = vec![0.0; 1024 * 2];
        engine.render_stereo(&mut quiet);
        assert!(
            peak_abs(&quiet) < 1e-5,
            "reset_sfx must silence active SFX & beams cleanly"
        );
    }

    #[test]
    fn polyblep_pulse_attenuates_high_frequency_aliasing_vs_naive() {
        // Measure non-harmonic folded aliasing energy on a high-pitched 25% duty pulse (3713 Hz
        // at 44.1 kHz) compared to a naive non-BLEP pulse using a windowed DFT.
        let sr = 44100.0_f64;
        let freq = 3713.0_f64;
        let n = 2048usize;
        let duty = 0.25_f64;

        let mut osc = crate::osc::NesOsc::new(0x1111);
        let mut blep_sig = vec![0.0_f64; n];
        let mut naive_sig = vec![0.0_f64; n];
        let mut phase = 0.0_f64;
        let dt = freq / sr;

        for i in 0..n {
            let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos();
            blep_sig[i] = osc.next_sample(
                crate::osc::Waveform::Pulse(crate::osc::DutyCycle::D25),
                freq as f32,
                sr as f32,
            ) as f64
                * w;
            phase += dt;
            if phase >= 1.0 {
                phase -= 1.0;
            }
            let raw = if phase < duty { 1.0 - duty } else { -duty };
            naive_sig[i] = (raw * 1.12).clamp(-1.0, 1.0) * w;
        }

        // Sum DFT power across bins above Nyquist/2 (`k in n/4..n/2`) excluding true harmonic bins
        // (`m * freq` for integer `m = 1..=5`, ±3 bins for Hann window mainlobe).
        let is_near_true_harmonic = |k: usize| -> bool {
            let bin_hz = (k as f64) * sr / (n as f64);
            for m in 1..=6 {
                let h = (m as f64) * freq;
                if h < sr * 0.5 && (bin_hz - h).abs() < 95.0 {
                    return true;
                }
            }
            false
        };

        let mut blep_alias = 0.0_f64;
        let mut naive_alias = 0.0_f64;
        for k in (n / 4)..(n / 2) {
            if is_near_true_harmonic(k) {
                continue;
            }
            let mut br = 0.0_f64;
            let mut bi = 0.0_f64;
            let mut nr = 0.0_f64;
            let mut ni = 0.0_f64;
            let omega = 2.0 * std::f64::consts::PI * (k as f64) / (n as f64);
            for i in 0..n {
                let ang = omega * (i as f64);
                let (s, c) = ang.sin_cos();
                br += blep_sig[i] * c;
                bi -= blep_sig[i] * s;
                nr += naive_sig[i] * c;
                ni -= naive_sig[i] * s;
            }
            blep_alias += br * br + bi * bi;
            naive_alias += nr * nr + ni * ni;
        }

        assert!(
            blep_alias < naive_alias * 0.15,
            "PolyBLEP must strongly attenuate folded aliasing vs naive pulse (blep={blep_alias:.2}, naive={naive_alias:.2})"
        );
    }

    #[test]
    fn procedural_composer_generates_non_identical_consecutive_sections() {
        let mut seq = BgmSequencer::new(48000.0);
        seq.set_biome(0, 1337);
        seq.set_mode(BgmMode::CryptCalm);

        let pat0 = *seq.current_lead_pattern();
        let mut seen_sections = 0u32;
        let mut pat1 = pat0;
        let mut pat2 = pat0;

        // Advance sample-by-sample until 2 section boundaries have passed (~18s total).
        for _ in 0..(48000 * 24) {
            let _ = seq.next_stereo();
            let c = seq.current_section_counter();
            if c == 1 && seen_sections < 1 {
                pat1 = *seq.current_lead_pattern();
                seen_sections = 1;
            } else if c == 2 && seen_sections < 2 {
                pat2 = *seq.current_lead_pattern();
                seen_sections = 2;
                break;
            }
        }
        assert_eq!(seen_sections, 2, "must advance through at least 2 procedural section boundaries");
        assert_ne!(pat0, pat1, "section 0 and section 1 lead melodies must differ");
        assert_ne!(pat1, pat2, "section 1 and section 2 lead melodies must differ");
        assert_ne!(pat0, pat2, "section 0 and section 2 lead melodies must differ");
    }

    #[test]
    fn all_four_biomes_produce_distinct_pitches_and_modes() {
        let mut patterns = [[0i8; crate::bgm::STEPS_PER_PATTERN]; 4];
        // Track `(tonic_bass_pc, pitch_class_mask)` because relative modes like D Dorian
        // (`HighlandRuins`) and F Lydian (`AutumnSanctuary`) share the diatonic pitch collection
        // while having completely distinct tonal centers, harmonies, and melodies.
        let mut modal_signatures = [(0i8, 0u16); 4];

        for biome in 0..4u8 {
            let mut seq = BgmSequencer::new(48000.0);
            seq.set_biome(biome, 4242);
            // Advance past Intro into Section A for full thematic melody comparison.
            for _ in 0..(48000 * 12) {
                let _ = seq.next_stereo();
                if seq.current_section_counter() >= 1 {
                    break;
                }
            }
            patterns[biome as usize] = *seq.current_lead_pattern();
            let bass = seq.current_bass_pattern();
            let tonic_pc = bass.iter().copied().find(|&n| n >= 0).unwrap_or(-1) % 12;
            let mut mask = 0u16;
            for &note in &patterns[biome as usize] {
                if note >= 0 {
                    mask |= 1u16 << ((note % 12) as u16);
                }
            }
            modal_signatures[biome as usize] = (tonic_pc, mask);

            // Verify Engine renders bounded non-silent audio for every biome.
            let mut engine = AudioEngine::new(48000.0);
            engine.set_biome(biome, 4242);
            let mut buf = vec![0.0; 4096 * 2];
            engine.render_stereo(&mut buf);
            assert_bounded(&buf);
            assert!(peak_abs(&buf) > 0.02, "biome {biome} must produce audible BGM");
        }

        for a in 0..4 {
            for b in (a + 1)..4 {
                assert_ne!(
                    patterns[a], patterns[b],
                    "biomes {a} and {b} must produce distinct melodies"
                );
                assert_ne!(
                    modal_signatures[a], modal_signatures[b],
                    "biomes {a} and {b} must have distinct tonal/modal signatures ({:?} vs {:?})",
                    modal_signatures[a], modal_signatures[b]
                );
            }
        }
    }

    #[test]
    fn event_to_sfx_distance_attenuation_and_mend_chime() {
        let near_boom = SimEvent::Explosion {
            x: 2.0,
            y: 0.0,
            radius: 2.2,
            element: Element::Fire,
        };
        let mid_boom = SimEvent::Explosion {
            x: 14.0,
            y: 0.0,
            radius: 2.2,
            element: Element::Fire,
        };
        let far_boom = SimEvent::Explosion {
            x: 25.0,
            y: 0.0,
            radius: 2.2,
            element: Element::Fire,
        };

        let (_, near_g, _, _) = event_to_sfx(&near_boom, 0.0, 0.0).expect("near explosion audible");
        let (_, mid_g, _, _) = event_to_sfx(&mid_boom, 0.0, 0.0).expect("mid explosion audible");
        assert!(near_g >= 0.95, "within 6 tiles should be full gain, got {near_g}");
        assert!(
            mid_g > 0.05 && mid_g < near_g * 0.5,
            "14 tiles away should attenuate quadratically, got mid={mid_g} vs near={near_g}"
        );
        assert!(
            event_to_sfx(&far_boom, 0.0, 0.0).is_none(),
            "25 tiles away (> 22t) must be silent (None)"
        );

        // Verify Mend heal event maps to SPELL_MEND and renders audible chime.
        let mend_ev = SimEvent::SpellCast {
            x: 1.0,
            y: 1.0,
            elements: vec![],
            mode: CastMode::SelfCast,
            chant: "MEND!".into(),
            player_id: 1,
        };
        let (mend_id, mend_g, _, _) = event_to_sfx(&mend_ev, 0.0, 0.0).expect("Mend maps to sfx");
        assert_eq!(mend_id, sfx_id::SPELL_MEND);
        assert!(mend_g >= 0.99);

        let mut engine = AudioEngine::new(48000.0);
        engine.set_bgm_enabled(false);
        let mut flush = vec![0.0; 4096 * 2];
        engine.render_stereo(&mut flush);
        engine.process_events(&[mend_ev], 0.0, 0.0);
        let mut out = vec![0.0; 8192 * 2];
        engine.render_stereo(&mut out);
        assert_bounded(&out);
        assert!(peak_abs(&out) > 0.03, "Mend chime must be clearly audible");
    }

    #[test]
    fn bgm_set_mode_clears_stale_pending_mode() {
        let mut seq = BgmSequencer::new(48000.0);
        // Queue Calm -> Boss, then cancel back to Calm -> pending_mode must clear.
        seq.set_mode(BgmMode::Boss);
        assert_eq!(seq.pending_mode(), Some(BgmMode::Boss));
        seq.set_mode(BgmMode::CryptCalm);
        assert_eq!(seq.pending_mode(), None);

        // Enter Combat cleanly first.
        seq.set_mode(BgmMode::Combat);
        for _ in 0..(48000 * 2) {
            let _ = seq.next_stereo();
            if seq.current_mode() == BgmMode::Combat {
                break;
            }
        }
        assert_eq!(seq.current_mode(), BgmMode::Combat);

        // Queue Combat -> Boss, then immediately drop to CryptCalm before bar ends:
        // stale pending_mode = Some(Boss) MUST be cleared so we never jump to Boss!
        seq.set_mode(BgmMode::Boss);
        assert_eq!(seq.pending_mode(), Some(BgmMode::Boss));
        seq.set_mode(BgmMode::CryptCalm);
        assert_eq!(seq.pending_mode(), None);
        for _ in 0..(48000 * 2) {
            let _ = seq.next_stereo();
            assert_ne!(
                seq.current_mode(),
                BgmMode::Boss,
                "stale Boss transition must not fire after requesting CryptCalm"
            );
        }
    }

    #[test]
    fn extended_render_zero_nan_and_denormal_free() {
        let mut engine = AudioEngine::new(48000.0);
        engine.set_biome(3, 9999);
        engine.set_in_combat(true, false);
        engine.set_bgm_intensity(6);
        engine.set_beam_audio(true, 0, -0.35);

        let mut buf = vec![0.0; 2048 * 2];
        for step in 0..24 {
            if step == 4 {
                engine.set_beam_audio(false, 0, 0.0);
                engine.set_bgm_intensity(0);
            }
            if step == 10 {
                engine.set_muted(true);
            }
            if step == 14 {
                engine.set_muted(false);
                engine.set_beam_audio(true, 2, 0.4);
            }
            engine.render_stereo(&mut buf);
            for (i, &s) in buf.iter().enumerate() {
                assert!(s.is_finite(), "step {step} sample {i} non-finite: {s}");
                assert!(
                    s.abs() <= LIMITER_CEILING + 1e-5,
                    "step {step} sample {i} exceeded ceiling: {s}"
                );
                assert!(
                    s == 0.0 || s.abs() >= 1.0e-20,
                    "step {step} sample {i} leaked subnormal/denormal: {s:e}"
                );
            }
        }
    }
}
