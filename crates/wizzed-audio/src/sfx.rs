//! Procedural stereo 8-bit retro SFX synthesizer, spatial event mapper, and
//! continuous spell-channel loops for WIZZED.
//!
//! 100% allocation-free fixed-capacity voice pool suitable for `AudioWorklet` WASM.

use std::f64::consts::TAU as TAU_F64;

use wizzed_proto::{CastMode, ChannelKind, Element, SimEvent};

use crate::osc::{
    constant_power_pan, flush_denormal, midi_to_hz, DutyCycle, LfsrNoise, NesOsc, PitchCurve,
    PitchEnv, Voice, VolumeEnv, Waveform, MAX_PAN,
};

const MAX_SFX_VOICES: usize = 64;
const HARD_MAX_SFX_VOICES: usize = MAX_SFX_VOICES + 16;
const EVENT_THROTTLE_SLOTS: usize = 9;
const PAN_WORLD_SPAN: f32 = 9.0;
const ATTEN_FULL_DIST: f32 = 6.0;
const ATTEN_SILENT_DIST: f32 = 22.0;

/// Stable numeric SFX IDs shared across `wizzed-audio`, `wizzed-web`, and `wizzed-audio-worklet`.
pub mod sfx_id {
    pub const SPELL_FIRE: u32 = 0;
    pub const SPELL_ICE: u32 = 1;
    pub const SPELL_SHOCK: u32 = 2;
    pub const SPELL_SHIELD: u32 = 3;
    pub const SPELL_AOE_THUMP: u32 = 4;
    pub const SPELL_SELF_SHIMMER: u32 = 5;
    pub const EXPLOSION_FIRE: u32 = 6;
    pub const EXPLOSION_ICE: u32 = 7;
    pub const EXPLOSION_SHOCK: u32 = 8;
    pub const EXPLOSION_SHIELD: u32 = 9;
    pub const PRISM_SHATTER: u32 = 10;
    pub const PRISM_SHATTER_THERMAL: u32 = 11;
    pub const BONE_CREMATE: u32 = 12;
    pub const BONE_CREMATE_SABOTAGE: u32 = 13;
    pub const HIT_LIGHT: u32 = 14;
    pub const HIT_HEAVY: u32 = 15;
    pub const HIT_FRIENDLY_FIRE: u32 = 16;
    pub const BEAM_CROSS: u32 = 17;
    pub const SELF_FREEZE_BOWL: u32 = 18;
    pub const BOULDER_CRUSH: u32 = 19;
    pub const DOOR_OPENED: u32 = 20;
    pub const SECRET_FOUND: u32 = 21;
    pub const PLAYER_DOWN: u32 = 22;
    pub const PLAYER_DOWN_FF: u32 = 23;
    pub const PLAYER_REVIVED: u32 = 24;
    pub const RELIC_PICKED: u32 = 25;
    pub const BOSS_WARD_BREAK: u32 = 26;
    pub const RUN_STARTED: u32 = 27;
    pub const RUN_VICTORY: u32 = 28;
    pub const SPELL_MEND: u32 = 29;
    /// Packed multi-element/mode spell-chord ID space (`>= 0x1000`), keeping `0..=29` stable.
    pub const SPELL_COMBO_BASE: u32 = 0x1000;
}

#[inline]
fn pack_spell_combo(mode: CastMode, elements: &[Element]) -> u32 {
    let mode_bits: u32 = match mode {
        CastMode::Forward => 0,
        CastMode::SelfCast => 1,
        CastMode::AoE => 2,
    };
    let count = elements.len().min(4) as u32;
    let mut elem_bits = 0u32;
    for (i, &el) in elements.iter().take(4).enumerate() {
        elem_bits |= ((el as u32) & 0x3) << (i * 2);
    }
    sfx_id::SPELL_COMBO_BASE | (mode_bits << 11) | (count << 8) | elem_bits
}

#[inline]
fn unpack_spell_combo(id: u32) -> (CastMode, [Element; 4], usize) {
    let mode = match (id >> 11) & 0x3 {
        1 => CastMode::SelfCast,
        2 => CastMode::AoE,
        _ => CastMode::Forward,
    };
    let count = (((id >> 8) & 0x7) as usize).min(4);
    let mut elems = [Element::Fire; 4];
    for (i, slot) in elems.iter_mut().enumerate().take(count) {
        let code = ((id >> (i * 2)) & 0x3) as u8;
        *slot = Element::from_u8(code).unwrap_or(Element::Fire);
    }
    (mode, elems, count)
}

/// Smooth quadratic 2D Euclidean distance rolloff:
/// `1.0` within `6.0` tiles, smoothly decaying to `0.0` at `>= 22.0` tiles.
#[inline]
pub fn distance_attenuation(x: f32, y: f32, cam_x: f32, cam_y: f32) -> f32 {
    let dx = x - cam_x;
    let dy = y - cam_y;
    let dist_sq = dx * dx + dy * dy;
    if !dist_sq.is_finite() {
        return 1.0;
    }
    if dist_sq <= ATTEN_FULL_DIST * ATTEN_FULL_DIST {
        return 1.0;
    }
    if dist_sq >= ATTEN_SILENT_DIST * ATTEN_SILENT_DIST {
        return 0.0;
    }
    let dist = dist_sq.sqrt();
    let t = (dist - ATTEN_FULL_DIST) / (ATTEN_SILENT_DIST - ATTEN_FULL_DIST);
    (1.0 - t) * (1.0 - t)
}

/// Deterministic spatial pan calculation from world X relative to camera X (`±0.55`).
#[inline]
pub fn spatial_pan(event_x: f32, cam_x: f32) -> f32 {
    let dx = event_x - cam_x;
    if !dx.is_finite() {
        0.0
    } else {
        (dx / PAN_WORLD_SPAN).clamp(-MAX_PAN, MAX_PAN)
    }
}

/// Maps a simulation event to `(sfx_id, gain, pan, pitch)` for unified AudioWorklet & fallback dispatch.
/// Applies 2D Euclidean distance attenuation relative to `(cam_x, cam_y)` (full within 6 tiles,
/// smooth quadratic rolloff to silent beyond 22 tiles), clamps pan to `±0.55`, and keeps boss and
/// global fanfare events strictly centered (`pan = 0.0`).
pub fn event_to_sfx(ev: &SimEvent, cam_x: f32, cam_y: f32) -> Option<(u32, f32, f32, f32)> {
    match ev {
        SimEvent::SpellCast {
            x,
            y,
            elements,
            mode,
            chant,
            ..
        } => {
            let atten = distance_attenuation(*x, *y, cam_x, cam_y);
            if atten <= 0.005 {
                return None;
            }
            let pan = spatial_pan(*x, cam_x);
            if chant.eq_ignore_ascii_case("MEND!") || chant.to_ascii_uppercase().contains("MEND") {
                return Some((sfx_id::SPELL_MEND, atten, pan, 1.0));
            }
            let mode_pitch = match mode {
                CastMode::Forward => 1.0,
                CastMode::SelfCast => 1.12,
                CastMode::AoE => 0.88,
            };
            let (id, base_gain) = if elements.is_empty() {
                match mode {
                    CastMode::AoE => (sfx_id::SPELL_AOE_THUMP, 1.0),
                    CastMode::SelfCast => (sfx_id::SPELL_SELF_SHIMMER, 1.0),
                    CastMode::Forward => (sfx_id::SPELL_FIRE, 0.85),
                }
            } else if elements.len() == 1 && *mode == CastMode::Forward {
                let single_id = match elements[0] {
                    Element::Fire => sfx_id::SPELL_FIRE,
                    Element::Ice => sfx_id::SPELL_ICE,
                    Element::Shock => sfx_id::SPELL_SHOCK,
                    Element::Shield => sfx_id::SPELL_SHIELD,
                };
                (single_id, 0.95)
            } else {
                // Multi-element spell chord or AoE/SelfCast combo: encode full recipe into ID.
                (pack_spell_combo(*mode, elements), 1.0)
            };
            Some((id, base_gain * atten, pan, mode_pitch))
        }
        SimEvent::Explosion {
            x,
            y,
            radius,
            element,
        } => {
            let atten = distance_attenuation(*x, *y, cam_x, cam_y);
            if atten <= 0.005 {
                return None;
            }
            let pan = spatial_pan(*x, cam_x);
            let size = (radius / 2.2).clamp(0.75, 1.45);
            let id = match element {
                Element::Fire => sfx_id::EXPLOSION_FIRE,
                Element::Ice => sfx_id::EXPLOSION_ICE,
                Element::Shock => sfx_id::EXPLOSION_SHOCK,
                Element::Shield => sfx_id::EXPLOSION_SHIELD,
            };
            // Bigger blasts drop pitch slightly for added weight.
            let pitch = (1.15 - size * 0.18).clamp(0.78, 1.15);
            Some((id, size.clamp(0.8, 1.25) * atten, pan, pitch))
        }
        SimEvent::PrismShatter { x, y, thermal } => {
            let atten = distance_attenuation(*x, *y, cam_x, cam_y);
            if atten <= 0.005 {
                return None;
            }
            let pan = spatial_pan(*x, cam_x);
            let id = if *thermal {
                sfx_id::PRISM_SHATTER_THERMAL
            } else {
                sfx_id::PRISM_SHATTER
            };
            Some((id, atten, pan, 1.0))
        }
        SimEvent::BoneCremate { x, y, sabotage } => {
            let atten = distance_attenuation(*x, *y, cam_x, cam_y);
            if atten <= 0.005 {
                return None;
            }
            let pan = spatial_pan(*x, cam_x);
            let id = if *sabotage {
                sfx_id::BONE_CREMATE_SABOTAGE
            } else {
                sfx_id::BONE_CREMATE
            };
            Some((id, if *sabotage { 1.1 } else { 0.95 } * atten, pan, 1.0))
        }
        SimEvent::HitImpact {
            x,
            y,
            amount,
            friendly_fire,
            heavy,
        } => {
            let atten = distance_attenuation(*x, *y, cam_x, cam_y);
            if atten <= 0.005 {
                return None;
            }
            let pan = spatial_pan(*x, cam_x);
            let weight = (amount / 25.0).clamp(0.65, 1.3);
            let id = if *friendly_fire {
                sfx_id::HIT_FRIENDLY_FIRE
            } else if *heavy {
                sfx_id::HIT_HEAVY
            } else {
                sfx_id::HIT_LIGHT
            };
            Some((id, weight * atten, pan, 1.0))
        }
        SimEvent::BeamCross { x, y } => {
            let atten = distance_attenuation(*x, *y, cam_x, cam_y);
            if atten <= 0.005 {
                return None;
            }
            Some((sfx_id::BEAM_CROSS, atten, spatial_pan(*x, cam_x), 1.0))
        }
        SimEvent::SelfFreezeBowl { x, y } => {
            let atten = distance_attenuation(*x, *y, cam_x, cam_y);
            if atten <= 0.005 {
                return None;
            }
            Some((sfx_id::SELF_FREEZE_BOWL, atten, spatial_pan(*x, cam_x), 1.0))
        }
        SimEvent::BoulderCrush { x, y } => {
            let atten = distance_attenuation(*x, *y, cam_x, cam_y);
            if atten <= 0.005 {
                return None;
            }
            Some((sfx_id::BOULDER_CRUSH, atten, spatial_pan(*x, cam_x), 1.0))
        }
        SimEvent::DoorOpened { x, y } => {
            let atten = distance_attenuation(*x, *y, cam_x, cam_y).max(0.45);
            Some((sfx_id::DOOR_OPENED, 0.95 * atten, spatial_pan(*x, cam_x) * 0.6, 1.0))
        }
        SimEvent::SecretFound { x, y } => {
            let atten = distance_attenuation(*x, *y, cam_x, cam_y).max(0.65);
            Some((sfx_id::SECRET_FOUND, atten, spatial_pan(*x, cam_x) * 0.5, 1.0))
        }
        SimEvent::RoomCleared { .. } => Some((sfx_id::SECRET_FOUND, 0.95, 0.0, 1.12)),
        SimEvent::PlayerDown { friendly_fire, .. } => {
            let id = if *friendly_fire {
                sfx_id::PLAYER_DOWN_FF
            } else {
                sfx_id::PLAYER_DOWN
            };
            Some((id, 1.0, 0.0, 1.0))
        }
        SimEvent::PlayerRevived { .. } => Some((sfx_id::PLAYER_REVIVED, 1.0, 0.0, 1.0)),
        SimEvent::RelicPicked { .. } => Some((sfx_id::RELIC_PICKED, 1.0, 0.0, 1.0)),
        SimEvent::BossWardBreak { phase, .. } => {
            // Boss events are strictly centered (`pan = 0.0`).
            let pitch = 2.0_f32.powf(((*phase).min(4) as f32 * 2.0) / 12.0);
            Some((sfx_id::BOSS_WARD_BREAK, 1.1, 0.0, pitch))
        }
        SimEvent::RunStarted { floor, .. } => {
            let shift = (floor.saturating_sub(1)).min(6) as f32;
            let pitch = 2.0_f32.powf(shift / 12.0);
            Some((sfx_id::RUN_STARTED, 1.0, 0.0, pitch))
        }
        SimEvent::RunVictory { .. } => Some((sfx_id::RUN_VICTORY, 1.0, 0.0, 1.0)),
    }
}

/// Manages all active one-shot stereo SFX voices and continuous spell-channel audio.
/// Uses strictly fixed-capacity preallocated storage (zero heap allocations).
pub struct SfxEngine {
    sample_rate: f32,
    voices: [Option<Voice>; HARD_MAX_SFX_VOICES],
    rng_seed: u16,
    channel: ChannelSynth,
    sample_clock: u64,
    last_event_sample: [u64; EVENT_THROTTLE_SLOTS],
    voice_norm_env: f32,
    voice_norm_alpha: f32,
}

impl Default for SfxEngine {
    fn default() -> Self {
        Self::new(44100.0)
    }
}

impl SfxEngine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut eng = Self {
            sample_rate: sr,
            voices: std::array::from_fn(|_| None),
            rng_seed: 0x4E53,
            channel: ChannelSynth::new(sr),
            sample_clock: sr as u64 * 10, // start offset so first triggers are never throttled
            last_event_sample: [0; EVENT_THROTTLE_SLOTS],
            voice_norm_env: 1.0,
            voice_norm_alpha: 0.01,
        };
        eng.recompute_rates();
        eng
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(8000.0);
        if (sr - self.sample_rate).abs() < 0.5 {
            return;
        }
        self.sample_rate = sr;
        self.channel.set_sample_rate(sr);
        self.recompute_rates();
    }

    fn recompute_rates(&mut self) {
        let dt = 1.0 / self.sample_rate;
        self.voice_norm_alpha = (1.0 - (-60.0 * dt).exp()).clamp(0.001, 1.0);
    }

    /// Silence all active SFX voices and beam channel cleanly (e.g. on iOS audio resume).
    pub fn reset(&mut self) {
        for slot in &mut self.voices {
            *slot = None;
        }
        self.channel.reset();
        self.voice_norm_env = 1.0;
    }

    pub fn set_channel_sound(&mut self, kind: Option<ChannelKind>) {
        match kind {
            Some(ChannelKind::ShockBeam) => self.set_beam_audio(true, 0, 0.0),
            Some(ChannelKind::CryoBeam) => self.set_beam_audio(true, 1, 0.0),
            Some(ChannelKind::Flamethrower) => self.set_beam_audio(true, 2, 0.0),
            None => self.set_beam_audio(false, 0, 0.0),
        }
    }

    /// Set continuous channeled beam audio (`kind`: `0 = ShockBeam`, `1 = CryoBeam`, `2 = Flamethrower`).
    pub fn set_beam_audio(&mut self, active: bool, kind: u32, pan: f32) {
        let ck = if active {
            Some(match kind {
                0 => ChannelKind::ShockBeam,
                1 => ChannelKind::CryoBeam,
                _ => ChannelKind::Flamethrower,
            })
        } else {
            None
        };
        self.channel.set_kind_and_pan(ck, pan);
    }

    /// Process a batch of simulation events into procedural stereo 8-bit SFX voices.
    pub fn process_events(&mut self, events: &[SimEvent], listener_x: f32, listener_y: f32) {
        for event in events {
            self.trigger_event(event, listener_x, listener_y);
        }
    }

    /// Trigger a spatialized procedural SFX by numeric `sfx_id`.
    pub fn trigger_sfx_id(&mut self, id: u32, gain: f32, pan: f32, pitch: f32) {
        let g = if gain.is_finite() {
            gain.clamp(0.0, 1.6)
        } else {
            1.0
        };
        if g <= 0.001 {
            return;
        }
        let p = if pan.is_finite() {
            pan.clamp(-MAX_PAN, MAX_PAN)
        } else {
            0.0
        };
        let pm = if pitch.is_finite() {
            pitch.clamp(0.5, 2.0)
        } else {
            1.0
        };

        if id >= sfx_id::SPELL_COMBO_BASE {
            if self.allow_throttled(0, 0.025) {
                let (mode, elems, count) = unpack_spell_combo(id);
                self.play_spell_cast(&elems[..count], mode, g, p);
            }
            return;
        }

        match id {
            sfx_id::SPELL_FIRE => {
                if self.allow_throttled(0, 0.025) {
                    self.play_spell_element(Element::Fire, 0.0, pm, 0.28 * g, p);
                }
            }
            sfx_id::SPELL_ICE => {
                if self.allow_throttled(0, 0.025) {
                    self.play_spell_element(Element::Ice, 0.0, pm, 0.28 * g, p);
                }
            }
            sfx_id::SPELL_SHOCK => {
                if self.allow_throttled(0, 0.025) {
                    self.play_spell_element(Element::Shock, 0.0, pm, 0.28 * g, p);
                }
            }
            sfx_id::SPELL_SHIELD => {
                if self.allow_throttled(0, 0.025) {
                    self.play_spell_element(Element::Shield, 0.0, pm, 0.28 * g, p);
                }
            }
            sfx_id::SPELL_AOE_THUMP => {
                if self.allow_throttled(0, 0.025) {
                    let s = self.next_seed();
                    self.push_voice(
                        Voice::new(
                            Waveform::Triangle,
                            PitchEnv::sweep(140.0 * pm, 44.0 * pm, PitchCurve::Exp),
                            VolumeEnv::percussive(0.003, 0.025, 0.15),
                            0.18,
                            0.34 * g,
                            s,
                        )
                        .with_pan(0.0), // sub-bass thump centered
                    );
                }
            }
            sfx_id::SPELL_SELF_SHIMMER => {
                if self.allow_throttled(0, 0.025) {
                    let s = self.next_seed();
                    self.push_voice(
                        Voice::new(
                            Waveform::Pulse(DutyCycle::D50),
                            PitchEnv::sweep(523.25 * pm, 784.0 * pm, PitchCurve::Stepped(4)),
                            VolumeEnv::percussive(0.004, 0.02, 0.12),
                            0.15,
                            0.20 * g,
                            s,
                        )
                        .with_pan(p),
                    );
                }
            }
            sfx_id::EXPLOSION_FIRE => {
                if self.allow_throttled(1, 0.028) {
                    self.play_explosion(2.2 * g.clamp(0.75, 1.4), Element::Fire, g.min(1.2), p, pm);
                }
            }
            sfx_id::EXPLOSION_ICE => {
                if self.allow_throttled(1, 0.028) {
                    self.play_explosion(2.2 * g.clamp(0.75, 1.4), Element::Ice, g.min(1.2), p, pm);
                }
            }
            sfx_id::EXPLOSION_SHOCK => {
                if self.allow_throttled(1, 0.028) {
                    self.play_explosion(
                        2.2 * g.clamp(0.75, 1.4),
                        Element::Shock,
                        g.min(1.2),
                        p,
                        pm,
                    );
                }
            }
            sfx_id::EXPLOSION_SHIELD => {
                if self.allow_throttled(1, 0.028) {
                    self.play_explosion(
                        2.2 * g.clamp(0.75, 1.4),
                        Element::Shield,
                        g.min(1.2),
                        p,
                        pm,
                    );
                }
            }
            sfx_id::PRISM_SHATTER => {
                if self.allow_throttled(2, 0.030) {
                    self.play_prism_shatter(false, g, p, pm);
                }
            }
            sfx_id::PRISM_SHATTER_THERMAL => {
                if self.allow_throttled(2, 0.030) {
                    self.play_prism_shatter(true, g, p, pm);
                }
            }
            sfx_id::BONE_CREMATE => {
                if self.allow_throttled(3, 0.030) {
                    self.play_bone_cremate(false, g, p);
                }
            }
            sfx_id::BONE_CREMATE_SABOTAGE => {
                self.play_bone_cremate(true, g, p);
            }
            sfx_id::HIT_LIGHT => {
                if self.allow_throttled(4, 0.028) {
                    self.play_hit_impact(22.0 * g, false, false, g.min(1.15), p, pm);
                }
            }
            sfx_id::HIT_HEAVY => {
                if self.allow_throttled(4, 0.028) {
                    self.play_hit_impact(36.0 * g, false, true, g.min(1.25), p, pm);
                }
            }
            sfx_id::HIT_FRIENDLY_FIRE => {
                if self.allow_throttled(8, 0.028) {
                    self.play_hit_impact(28.0 * g, true, true, g.min(1.2), p, pm);
                }
            }
            sfx_id::BEAM_CROSS => {
                if self.allow_throttled(5, 0.045) {
                    self.play_beam_cross(g, p);
                }
            }
            sfx_id::SELF_FREEZE_BOWL => {
                if self.allow_throttled(6, 0.035) {
                    self.play_self_freeze_bowl(g, p);
                }
            }
            sfx_id::BOULDER_CRUSH => {
                if self.allow_throttled(7, 0.035) {
                    self.play_boulder_crush(g, p);
                }
            }
            sfx_id::DOOR_OPENED => self.play_door_opened(g, p),
            sfx_id::SECRET_FOUND => self.play_secret_found(g, p),
            sfx_id::PLAYER_DOWN => self.play_player_down(false),
            sfx_id::PLAYER_DOWN_FF => self.play_player_down(true),
            sfx_id::PLAYER_REVIVED => self.play_player_revived(),
            sfx_id::RELIC_PICKED => self.play_relic_picked(),
            sfx_id::BOSS_WARD_BREAK => self.play_boss_ward_break(pm, g),
            sfx_id::RUN_STARTED => self.play_run_started_pitch(pm),
            sfx_id::RUN_VICTORY => self.play_run_victory(),
            sfx_id::SPELL_MEND => {
                if self.allow_throttled(0, 0.025) {
                    self.play_mend_heal(g, p);
                }
            }
            _ => {}
        }
    }

    /// Fast-path expiry while muted: advance voice timers in O(voices) without synthesizing samples.
    pub fn advance_muted(&mut self, num_frames: usize) {
        let dt_total = num_frames as f32 / self.sample_rate;
        self.sample_clock = self.sample_clock.wrapping_add(num_frames as u64);
        for slot in &mut self.voices {
            if let Some(v) = slot.as_mut() {
                v.elapsed_secs += dt_total;
                if v.is_finished() || v.is_stealing() {
                    *slot = None;
                }
            }
        }
        self.channel.advance_muted(dt_total);
    }

    /// Render a single stereo `(L, R)` mixed SFX + continuous channel sample with voice-count normalization.
    #[inline]
    pub fn next_stereo(&mut self) -> (f32, f32) {
        let sr = self.sample_rate;
        self.sample_clock = self.sample_clock.wrapping_add(1);

        let (mut sum_l, mut sum_r) = self.channel.next_stereo(sr);
        let mut active_count: u32 = if self.channel.is_sounding() { 1 } else { 0 };

        for slot in &mut self.voices {
            if let Some(v) = slot.as_mut() {
                let (vl, vr) = v.next_stereo(sr);
                sum_l += vl;
                sum_r += vr;
                if vl != 0.0 || vr != 0.0 {
                    active_count += 1;
                }
                if v.is_finished() {
                    *slot = None;
                }
            }
        }

        // Smooth voice-count normalization prevents 20 simultaneous blasts from overwhelming the mix.
        let target_norm = if active_count > 4 {
            (4.0 / (active_count as f32)).sqrt()
        } else {
            1.0
        };
        self.voice_norm_env += (target_norm - self.voice_norm_env) * self.voice_norm_alpha;

        (sum_l * self.voice_norm_env, sum_r * self.voice_norm_env)
    }

    #[inline]
    fn allow_throttled(&mut self, slot: usize, min_gap_secs: f32) -> bool {
        let min_gap_samples = (min_gap_secs * self.sample_rate).round() as u64;
        if self
            .sample_clock
            .saturating_sub(self.last_event_sample[slot])
            < min_gap_samples
        {
            return false;
        }
        self.last_event_sample[slot] = self.sample_clock;
        true
    }

    #[inline]
    fn next_seed(&mut self) -> u16 {
        let mut x = self.rng_seed;
        x ^= x << 7;
        x ^= x >> 9;
        x ^= x << 8;
        if x == 0 {
            x = 0xACE1;
        }
        self.rng_seed = x;
        x
    }

    fn push_voice(&mut self, voice: Voice) {
        let mut active_non_stealing = 0usize;
        let mut free_idx: Option<usize> = None;
        let mut steal_candidate: Option<(usize, f32)> = None;
        let mut shortest_any: Option<(usize, f32)> = None;

        for (i, slot) in self.voices.iter().enumerate() {
            match slot {
                None => {
                    if free_idx.is_none() {
                        free_idx = Some(i);
                    }
                }
                Some(v) => {
                    let rem = v.remaining_secs();
                    if shortest_any.map(|(_, r)| rem < r).unwrap_or(true) {
                        shortest_any = Some((i, rem));
                    }
                    if !v.is_stealing() {
                        active_non_stealing += 1;
                        if steal_candidate.map(|(_, r)| rem < r).unwrap_or(true) {
                            steal_candidate = Some((i, rem));
                        }
                    }
                }
            }
        }

        if active_non_stealing >= MAX_SFX_VOICES {
            if let Some((idx, _)) = steal_candidate {
                if let Some(v) = self.voices[idx].as_mut() {
                    v.begin_steal_fade();
                }
            }
        }

        if let Some(idx) = free_idx {
            self.voices[idx] = Some(voice);
        } else if let Some((idx, _)) = shortest_any {
            self.voices[idx] = Some(voice);
        }
    }

    fn trigger_event(&mut self, event: &SimEvent, lx: f32, ly: f32) {
        // Unified dispatch path: fallback AudioEngine and AudioWorklet share the exact same
        // `event_to_sfx -> trigger_sfx_id` mapping so both paths never diverge.
        if let Some((id, gain, pan, pitch)) = event_to_sfx(event, lx, ly) {
            self.trigger_sfx_id(id, gain, pan, pitch);
        }
    }

    /// Bright emerald harmonic Mend chime (`G5 -> B5 -> D6 -> G6` + warm triangle pad).
    fn play_mend_heal(&mut self, g: f32, pan: f32) {
        const CHIME: [f32; 4] = [79.0, 83.0, 86.0, 91.0];
        for (i, &midi) in CHIME.iter().enumerate() {
            let last = i == CHIME.len() - 1;
            let s = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(if last { DutyCycle::D50 } else { DutyCycle::D25 }),
                    PitchEnv::constant(midi_to_hz(midi))
                        .with_vibrato(if last { 6.0 } else { 0.0 }, 14.0),
                    VolumeEnv::note(0.003, 0.05, 0.65, if last { 0.18 } else { 0.04 }),
                    if last { 0.30 } else { 0.085 },
                    0.20 * g,
                    s,
                )
                .with_pan(pan)
                .with_delay(i as f32 * 0.042),
            );
        }
        let s_pad = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Triangle,
                PitchEnv::sweep(midi_to_hz(67.0), midi_to_hz(74.0), PitchCurve::Exp),
                VolumeEnv::note(0.008, 0.09, 0.60, 0.14),
                0.32,
                0.24 * g,
                s_pad,
            )
            .with_pan(pan * 0.5),
        );
    }

    fn play_spell_element(&mut self, elem: Element, delay: f32, interval: f32, amp: f32, pan: f32) {
        match elem {
            Element::Fire => {
                let s1 = self.next_seed();
                self.push_voice(
                    Voice::new(
                        Waveform::Noise { periodic: false },
                        PitchEnv::sweep(2600.0, 620.0, PitchCurve::Exp),
                        VolumeEnv::percussive(0.008, 0.03, 0.14),
                        0.18,
                        amp * 0.95,
                        s1,
                    )
                    .with_pan(pan)
                    .with_delay(delay)
                    .with_lowpass(1450.0),
                );
                let s2 = self.next_seed();
                self.push_voice(
                    Voice::new(
                        Waveform::Pulse(DutyCycle::D25),
                        PitchEnv::sweep(220.0 * interval, 390.0 * interval, PitchCurve::Exp),
                        VolumeEnv::percussive(0.005, 0.015, 0.09),
                        0.12,
                        amp * 0.72,
                        s2,
                    )
                    .with_pan(pan)
                    .with_delay(delay),
                );
            }
            Element::Ice => {
                let s1 = self.next_seed();
                self.push_voice(
                    Voice::new(
                        Waveform::Pulse(DutyCycle::D12_5),
                        PitchEnv::sweep(
                            1046.5 * interval,
                            1568.0 * interval,
                            PitchCurve::Stepped(4),
                        ),
                        VolumeEnv::percussive(0.002, 0.02, 0.14),
                        0.17,
                        amp * 0.85,
                        s1,
                    )
                    .with_pan(pan)
                    .with_delay(delay),
                );
                let s2 = self.next_seed();
                self.push_voice(
                    Voice::new(
                        Waveform::Pulse(DutyCycle::D50),
                        PitchEnv::constant(2093.0 * interval).with_vibrato(18.0, 22.0),
                        VolumeEnv::percussive(0.003, 0.01, 0.12),
                        0.14,
                        amp * 0.45,
                        s2,
                    )
                    .with_pan(pan)
                    .with_delay(delay + 0.015),
                );
            }
            Element::Shock => {
                let s1 = self.next_seed();
                self.push_voice(
                    Voice::new(
                        Waveform::Pulse(DutyCycle::D12_5),
                        PitchEnv::sweep(
                            1760.0 * interval,
                            240.0 * interval,
                            PitchCurve::Stepped(7),
                        ),
                        VolumeEnv::percussive(0.002, 0.012, 0.11),
                        0.13,
                        amp * 0.9,
                        s1,
                    )
                    .with_pan(pan)
                    .with_delay(delay),
                );
                let s2 = self.next_seed();
                self.push_voice(
                    Voice::new(
                        Waveform::Noise { periodic: true },
                        PitchEnv::sweep(4800.0, 1200.0, PitchCurve::Stepped(5)),
                        VolumeEnv::percussive(0.002, 0.01, 0.075),
                        0.09,
                        amp * 0.7,
                        s2,
                    )
                    .with_pan(pan)
                    .with_delay(delay),
                );
            }
            Element::Shield => {
                let s1 = self.next_seed();
                self.push_voice(
                    Voice::new(
                        Waveform::Triangle,
                        PitchEnv::sweep(175.0 * interval, 68.0 * interval, PitchCurve::Exp),
                        VolumeEnv::percussive(0.003, 0.03, 0.15),
                        0.19,
                        amp * 1.15,
                        s1,
                    )
                    .with_pan(0.0) // sub-bass punch centered
                    .with_delay(delay),
                );
                let s2 = self.next_seed();
                self.push_voice(
                    Voice::new(
                        Waveform::Pulse(DutyCycle::D50),
                        PitchEnv::sweep(330.0 * interval, 440.0 * interval, PitchCurve::Stepped(3)),
                        VolumeEnv::percussive(0.004, 0.025, 0.14),
                        0.17,
                        amp * 0.65,
                        s2,
                    )
                    .with_pan(pan)
                    .with_delay(delay),
                );
            }
        }
    }

    fn play_spell_cast(&mut self, elements: &[Element], mode: CastMode, g: f32, pan: f32) {
        let mode_pitch = match mode {
            CastMode::Forward => 1.0,
            CastMode::SelfCast => 1.12,
            CastMode::AoE => 0.88,
        };

        if elements.is_empty() {
            let s = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(DutyCycle::D25),
                    PitchEnv::sweep(440.0 * mode_pitch, 260.0 * mode_pitch, PitchCurve::Exp),
                    VolumeEnv::percussive(0.004, 0.01, 0.09),
                    0.11,
                    0.22 * g,
                    s,
                )
                .with_pan(pan),
            );
            return;
        }

        let combo_scale = 1.0 / (elements.len() as f32).sqrt();
        for (idx, &elem) in elements.iter().take(4).enumerate() {
            let delay = idx as f32 * 0.022;
            let interval = 2.0_f32.powf((idx as f32 * 3.0) / 12.0) * mode_pitch;
            let amp = 0.28 * g * combo_scale;
            self.play_spell_element(elem, delay, interval, amp, pan);
        }

        match mode {
            CastMode::AoE => {
                let s = self.next_seed();
                self.push_voice(
                    Voice::new(
                        Waveform::Triangle,
                        PitchEnv::sweep(140.0, 44.0, PitchCurve::Exp),
                        VolumeEnv::percussive(0.003, 0.025, 0.15),
                        0.18,
                        0.34 * g,
                        s,
                    )
                    .with_pan(0.0),
                );
            }
            CastMode::SelfCast => {
                let s = self.next_seed();
                self.push_voice(
                    Voice::new(
                        Waveform::Pulse(DutyCycle::D50),
                        PitchEnv::sweep(523.25, 784.0, PitchCurve::Stepped(4)),
                        VolumeEnv::percussive(0.004, 0.02, 0.12),
                        0.15,
                        0.18 * g,
                        s,
                    )
                    .with_pan(pan)
                    .with_delay(0.02),
                );
            }
            CastMode::Forward => {}
        }
    }

    fn play_explosion(&mut self, radius: f32, element: Element, g: f32, pan: f32, pitch: f32) {
        let size = (radius / 2.2).clamp(0.75, 1.45);
        let dur = 0.34 * size;

        let s1 = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Noise { periodic: false },
                PitchEnv::sweep(3400.0, 260.0, PitchCurve::Stepped(8)).scaled(pitch),
                VolumeEnv::percussive(0.003, 0.05 * size, dur),
                dur + 0.06,
                0.42 * g,
                s1,
            )
            .with_pan(pan)
            .with_lowpass(1250.0),
        );

        // Sub-bass explosion punch stays centered so phone speakers stay punchy.
        let s2 = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Triangle,
                PitchEnv::sweep(145.0, 32.0, PitchCurve::Exp).scaled(pitch),
                VolumeEnv::percussive(0.002, 0.04, 0.24 * size),
                0.29 * size,
                0.46 * g,
                s2,
            )
            .with_pan(0.0),
        );

        let s3 = self.next_seed();
        match element {
            Element::Fire => {
                self.push_voice(
                    Voice::new(
                        Waveform::Pulse(DutyCycle::D25),
                        PitchEnv::sweep(210.0, 58.0, PitchCurve::Stepped(6)).scaled(pitch),
                        VolumeEnv::percussive(0.004, 0.02, 0.18),
                        0.21,
                        0.20 * g,
                        s3,
                    )
                    .with_pan(pan)
                    .with_lowpass(950.0),
                );
            }
            Element::Ice => {
                self.push_voice(
                    Voice::new(
                        Waveform::Noise { periodic: false },
                        PitchEnv::sweep(9200.0, 3600.0, PitchCurve::Linear).scaled(pitch),
                        VolumeEnv::percussive(0.002, 0.015, 0.16),
                        0.18,
                        0.22 * g,
                        s3,
                    )
                    .with_pan(pan),
                );
            }
            Element::Shock => {
                self.push_voice(
                    Voice::new(
                        Waveform::Noise { periodic: true },
                        PitchEnv::sweep(4200.0, 520.0, PitchCurve::Stepped(9)).scaled(pitch),
                        VolumeEnv::percussive(0.002, 0.025, 0.20),
                        0.23,
                        0.26 * g,
                        s3,
                    )
                    .with_pan(pan),
                );
            }
            Element::Shield => {
                self.push_voice(
                    Voice::new(
                        Waveform::Pulse(DutyCycle::D50),
                        PitchEnv::sweep(280.0, 92.0, PitchCurve::Exp).scaled(pitch),
                        VolumeEnv::percussive(0.003, 0.03, 0.22),
                        0.26,
                        0.22 * g,
                        s3,
                    )
                    .with_pan(pan),
                );
            }
        }
    }

    fn play_prism_shatter(&mut self, thermal: bool, g: f32, pan: f32, pitch: f32) {
        const SHARD_NOTES: [f32; 6] = [88.0, 95.0, 91.0, 98.0, 93.0, 100.0];
        for (i, &midi) in SHARD_NOTES.iter().enumerate() {
            let s = self.next_seed();
            let hz = midi_to_hz(midi) * pitch;
            let duty = if i % 2 == 0 {
                DutyCycle::D12_5
            } else {
                DutyCycle::D25
            };
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(duty),
                    PitchEnv::sweep(hz, hz * 0.96, PitchCurve::Linear),
                    VolumeEnv::percussive(0.001, 0.012, 0.13),
                    0.15,
                    0.18 * g,
                    s,
                )
                .with_pan(pan)
                .with_delay(i as f32 * 0.024),
            );
        }

        for i in 0..3 {
            let s = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Noise { periodic: false },
                    PitchEnv::sweep(12000.0 - i as f32 * 1800.0, 4800.0, PitchCurve::Linear),
                    VolumeEnv::percussive(0.001, 0.008, 0.09),
                    0.11,
                    0.22 * g,
                    s,
                )
                .with_pan(pan)
                .with_delay(i as f32 * 0.035),
            );
        }

        if thermal {
            let s = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Noise { periodic: false },
                    PitchEnv::sweep(7400.0, 1100.0, PitchCurve::Exp),
                    VolumeEnv::percussive(0.004, 0.04, 0.28),
                    0.33,
                    0.26 * g,
                    s,
                )
                .with_pan(pan)
                .with_lowpass(3600.0),
            );
        }
    }

    fn play_bone_cremate(&mut self, sabotage: bool, g: f32, pan: f32) {
        const RATTLE_HZ: [f32; 3] = [1950.0, 2450.0, 1620.0];
        for (i, &hz) in RATTLE_HZ.iter().enumerate() {
            let s = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Noise { periodic: true },
                    PitchEnv::sweep(hz, hz * 0.65, PitchCurve::Stepped(3)),
                    VolumeEnv::percussive(0.001, 0.008, 0.045),
                    0.055,
                    0.24 * g,
                    s,
                )
                .with_pan(pan)
                .with_delay(i as f32 * 0.038),
            );
        }

        let s = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Noise { periodic: false },
                PitchEnv::sweep(1800.0, 8800.0, PitchCurve::Exp),
                VolumeEnv::percussive(0.025, 0.04, 0.22),
                0.29,
                0.23 * g,
                s,
            )
            .with_pan(pan)
            .with_delay(0.05)
            .with_lowpass(4200.0),
        );

        if sabotage {
            const CHORD: [f32; 3] = [62.0, 69.0, 74.0];
            for (i, &midi) in CHORD.iter().enumerate() {
                let s = self.next_seed();
                let duty = if i == 1 {
                    DutyCycle::D50
                } else {
                    DutyCycle::D25
                };
                self.push_voice(
                    Voice::new(
                        Waveform::Pulse(duty),
                        PitchEnv::constant(midi_to_hz(midi)).with_vibrato(7.0, 16.0),
                        VolumeEnv::note(0.004, 0.12, 0.55, 0.16),
                        0.42,
                        0.21 * g.max(0.75),
                        s,
                    )
                    .with_pan(pan * 0.5)
                    .with_delay(0.04),
                );
            }
            let sb = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Triangle,
                    PitchEnv::sweep(midi_to_hz(50.0), midi_to_hz(38.0), PitchCurve::Stepped(4)),
                    VolumeEnv::percussive(0.003, 0.06, 0.28),
                    0.35,
                    0.36 * g.max(0.75),
                    sb,
                )
                .with_pan(0.0)
                .with_delay(0.04),
            );
        }
    }

    fn play_hit_impact(
        &mut self,
        amount: f32,
        friendly_fire: bool,
        heavy: bool,
        g: f32,
        pan: f32,
        pitch: f32,
    ) {
        let weight = (amount / 25.0).clamp(0.6, 1.35) * if heavy { 1.25 } else { 1.0 };

        let s1 = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Triangle,
                PitchEnv::sweep(
                    if heavy { 155.0 } else { 210.0 },
                    if heavy { 42.0 } else { 62.0 },
                    PitchCurve::Exp,
                )
                .scaled(pitch),
                VolumeEnv::percussive(0.002, 0.015, if heavy { 0.14 } else { 0.085 }),
                if heavy { 0.16 } else { 0.105 },
                0.34 * g * weight.min(1.2),
                s1,
            )
            .with_pan(0.0),
        );

        let s2 = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Noise { periodic: false },
                PitchEnv::sweep(4200.0, 900.0, PitchCurve::Stepped(4)),
                VolumeEnv::percussive(0.001, 0.008, if heavy { 0.11 } else { 0.055 }),
                if heavy { 0.12 } else { 0.068 },
                0.24 * g * weight.min(1.15),
                s2,
            )
            .with_pan(pan)
            .with_lowpass(2400.0),
        );

        if friendly_fire {
            let s3 = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(DutyCycle::D12_5),
                    PitchEnv::sweep(880.0, 1245.0, PitchCurve::Stepped(3)),
                    VolumeEnv::percussive(0.002, 0.02, 0.055),
                    0.08,
                    0.24 * g.max(0.65),
                    s3,
                )
                .with_pan(pan),
            );
            let s4 = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(DutyCycle::D25),
                    PitchEnv::sweep(1175.0, 698.0, PitchCurve::Stepped(3)),
                    VolumeEnv::percussive(0.002, 0.02, 0.08),
                    0.105,
                    0.24 * g.max(0.65),
                    s4,
                )
                .with_pan(pan)
                .with_delay(0.072),
            );
        }
    }

    fn play_beam_cross(&mut self, g: f32, pan: f32) {
        let s1 = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Pulse(DutyCycle::D25),
                PitchEnv::sweep(320.0, 960.0, PitchCurve::Exp).with_vibrato(26.0, 140.0),
                VolumeEnv::note(0.015, 0.12, 0.7, 0.14),
                0.42,
                0.24 * g,
                s1,
            )
            .with_pan(pan),
        );
        let s2 = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Pulse(DutyCycle::D12_5),
                PitchEnv::sweep(880.0, 290.0, PitchCurve::Exp).with_vibrato(31.0, 165.0),
                VolumeEnv::note(0.015, 0.12, 0.65, 0.14),
                0.42,
                0.22 * g,
                s2,
            )
            .with_pan(-pan * 0.5),
        );
        let s3 = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Noise { periodic: true },
                PitchEnv::sweep(1400.0, 5200.0, PitchCurve::Exp),
                VolumeEnv::percussive(0.02, 0.08, 0.25),
                0.36,
                0.18 * g,
                s3,
            )
            .with_pan(pan),
        );
    }

    fn play_self_freeze_bowl(&mut self, g: f32, pan: f32) {
        const ICE_NOTES: [f32; 4] = [74.0, 78.0, 81.0, 86.0];
        for (i, &midi) in ICE_NOTES.iter().enumerate() {
            let s = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(DutyCycle::D12_5),
                    PitchEnv::constant(midi_to_hz(midi)),
                    VolumeEnv::percussive(0.002, 0.014, 0.11),
                    0.13,
                    0.18 * g,
                    s,
                )
                .with_pan(pan)
                .with_delay(i as f32 * 0.026),
            );
        }

        let s_noise = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Noise { periodic: false },
                PitchEnv::sweep(5400.0, 1900.0, PitchCurve::Exp),
                VolumeEnv::percussive(0.02, 0.06, 0.22),
                0.31,
                0.22 * g,
                s_noise,
            )
            .with_pan(pan)
            .with_delay(0.05)
            .with_lowpass(2800.0),
        );
        let s_tri = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Triangle,
                PitchEnv::sweep(260.0, 420.0, PitchCurve::Exp),
                VolumeEnv::percussive(0.01, 0.05, 0.16),
                0.22,
                0.24 * g,
                s_tri,
            )
            .with_pan(0.0)
            .with_delay(0.04),
        );
    }

    fn play_boulder_crush(&mut self, g: f32, pan: f32) {
        let s1 = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Triangle,
                PitchEnv::sweep(110.0, 28.0, PitchCurve::Exp),
                VolumeEnv::percussive(0.002, 0.05, 0.24),
                0.30,
                0.48 * g,
                s1,
            )
            .with_pan(0.0),
        );
        let s2 = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Noise { periodic: false },
                PitchEnv::sweep(1800.0, 190.0, PitchCurve::Stepped(7)),
                VolumeEnv::percussive(0.002, 0.045, 0.25),
                0.31,
                0.40 * g,
                s2,
            )
            .with_pan(pan)
            .with_lowpass(950.0),
        );
        let s3 = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Noise { periodic: true },
                PitchEnv::sweep(980.0, 260.0, PitchCurve::Stepped(5)),
                VolumeEnv::percussive(0.003, 0.02, 0.12),
                0.15,
                0.24 * g,
                s3,
            )
            .with_pan(pan)
            .with_delay(0.09)
            .with_lowpass(1200.0),
        );
    }

    fn play_door_opened(&mut self, g: f32, pan: f32) {
        let sg = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Noise { periodic: false },
                PitchEnv::sweep(680.0, 420.0, PitchCurve::Stepped(4)),
                VolumeEnv::percussive(0.01, 0.07, 0.14),
                0.22,
                0.20 * g,
                sg,
            )
            .with_pan(pan)
            .with_lowpass(700.0),
        );

        const NOTES: [f32; 4] = [62.0, 65.0, 69.0, 74.0];
        for (i, &midi) in NOTES.iter().enumerate() {
            let s = self.next_seed();
            let last = i == NOTES.len() - 1;
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(DutyCycle::D50),
                    PitchEnv::constant(midi_to_hz(midi)),
                    VolumeEnv::note(0.004, 0.05, 0.65, if last { 0.18 } else { 0.03 }),
                    if last { 0.34 } else { 0.095 },
                    0.22 * g,
                    s,
                )
                .with_pan(pan)
                .with_delay(0.04 + i as f32 * 0.075),
            );
        }
    }

    fn play_secret_found(&mut self, g: f32, pan: f32) {
        const MELODY: [f32; 8] = [79.0, 78.0, 75.0, 69.0, 68.0, 76.0, 80.0, 84.0];
        for (i, &midi) in MELODY.iter().enumerate() {
            let last = i == MELODY.len() - 1;
            let delay = i as f32 * 0.072;
            let dur = if last { 0.42 } else { 0.085 };
            let s1 = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(DutyCycle::D25),
                    PitchEnv::constant(midi_to_hz(midi))
                        .with_vibrato(if last { 6.5 } else { 0.0 }, 16.0),
                    VolumeEnv::note(0.003, 0.04, 0.72, if last { 0.16 } else { 0.02 }),
                    dur,
                    0.22 * g,
                    s1,
                )
                .with_pan(pan)
                .with_delay(delay),
            );
            let s2 = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(DutyCycle::D50),
                    PitchEnv::constant(midi_to_hz(midi - 12.0)),
                    VolumeEnv::note(0.004, 0.05, 0.55, if last { 0.18 } else { 0.02 }),
                    dur,
                    0.12 * g,
                    s2,
                )
                .with_pan(-pan * 0.4)
                .with_delay(delay),
            );
        }
    }

    fn play_player_down(&mut self, friendly_fire: bool) {
        const STEPS: [f32; 5] = [69.0, 67.0, 65.0, 64.0, 62.0];
        for (i, &midi) in STEPS.iter().enumerate() {
            let last = i == STEPS.len() - 1;
            let s = self.next_seed();
            let pitch = if last {
                PitchEnv::sweep(midi_to_hz(midi), midi_to_hz(midi - 5.0), PitchCurve::Exp)
                    .with_vibrato(if friendly_fire { 10.0 } else { 5.5 }, 35.0)
            } else {
                PitchEnv::constant(midi_to_hz(midi))
            };
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(DutyCycle::D50),
                    pitch,
                    VolumeEnv::note(0.004, 0.08, 0.65, if last { 0.18 } else { 0.03 }),
                    if last { 0.44 } else { 0.11 },
                    0.24,
                    s,
                )
                .with_pan(0.0)
                .with_delay(i as f32 * 0.095),
            );
        }

        let sb = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Triangle,
                PitchEnv::sweep(midi_to_hz(57.0), midi_to_hz(38.0), PitchCurve::Exp),
                VolumeEnv::percussive(0.005, 0.10, 0.48),
                0.62,
                0.34,
                sb,
            )
            .with_pan(0.0),
        );
    }

    fn play_player_revived(&mut self) {
        const NOTES: [f32; 6] = [62.0, 66.0, 69.0, 74.0, 78.0, 86.0];
        for (i, &midi) in NOTES.iter().enumerate() {
            let last = i == NOTES.len() - 1;
            let delay = i as f32 * 0.055;
            let dur = if last { 0.36 } else { 0.085 };
            let s1 = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(DutyCycle::D25),
                    PitchEnv::constant(midi_to_hz(midi))
                        .with_vibrato(if last { 7.0 } else { 0.0 }, 18.0),
                    VolumeEnv::note(0.003, 0.05, 0.72, if last { 0.14 } else { 0.02 }),
                    dur,
                    0.22,
                    s1,
                )
                .with_pan(0.0)
                .with_delay(delay),
            );
            if last {
                let s2 = self.next_seed();
                self.push_voice(
                    Voice::new(
                        Waveform::Pulse(DutyCycle::D50),
                        PitchEnv::constant(midi_to_hz(74.0)),
                        VolumeEnv::note(0.004, 0.06, 0.65, 0.16),
                        0.36,
                        0.17,
                        s2,
                    )
                    .with_pan(0.0)
                    .with_delay(delay),
                );
            }
        }
        let sb = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Triangle,
                PitchEnv::sweep(midi_to_hz(50.0), midi_to_hz(62.0), PitchCurve::Stepped(4)),
                VolumeEnv::note(0.005, 0.08, 0.75, 0.14),
                0.44,
                0.28,
                sb,
            )
            .with_pan(0.0),
        );
    }

    fn play_relic_picked(&mut self) {
        const NOTES: [f32; 5] = [67.0, 71.0, 74.0, 79.0, 83.0];
        for (i, &midi) in NOTES.iter().enumerate() {
            let last = i == NOTES.len() - 1;
            let s = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(if i % 2 == 0 {
                        DutyCycle::D12_5
                    } else {
                        DutyCycle::D25
                    }),
                    PitchEnv::constant(midi_to_hz(midi)),
                    VolumeEnv::note(0.003, 0.05, 0.7, if last { 0.16 } else { 0.02 }),
                    if last { 0.34 } else { 0.08 },
                    0.21,
                    s,
                )
                .with_pan(0.0)
                .with_delay(i as f32 * 0.06),
            );
        }
    }

    fn play_boss_ward_break(&mut self, pitch: f32, g: f32) {
        // Boss ward breaks are strictly centered (`pan = 0.0`).
        let s1 = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Noise { periodic: true },
                PitchEnv::sweep(7800.0, 640.0, PitchCurve::Stepped(10)),
                VolumeEnv::percussive(0.002, 0.06, 0.38),
                0.45,
                0.34 * g,
                s1,
            )
            .with_pan(0.0),
        );
        let s2 = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Noise { periodic: false },
                PitchEnv::sweep(11000.0, 1400.0, PitchCurve::Exp),
                VolumeEnv::percussive(0.002, 0.04, 0.32),
                0.38,
                0.30 * g,
                s2,
            )
            .with_pan(0.0)
            .with_lowpass(4800.0),
        );
        let s3 = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Triangle,
                PitchEnv::sweep(165.0, 34.0, PitchCurve::Exp),
                VolumeEnv::percussive(0.002, 0.05, 0.30),
                0.36,
                0.44 * g,
                s3,
            )
            .with_pan(0.0),
        );

        const HEROIC: [f32; 4] = [62.0, 69.0, 74.0, 81.0];
        for (i, &midi) in HEROIC.iter().enumerate() {
            let s = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(if i % 2 == 0 {
                        DutyCycle::D25
                    } else {
                        DutyCycle::D50
                    }),
                    PitchEnv::constant(midi_to_hz(midi) * pitch).with_vibrato(7.5, 18.0),
                    VolumeEnv::note(0.004, 0.14, 0.65, 0.22),
                    0.56,
                    0.18 * g,
                    s,
                )
                .with_pan(0.0)
                .with_delay(0.06 + i as f32 * 0.032),
            );
        }
    }

    fn play_run_started_pitch(&mut self, pitch: f32) {
        const NOTES: [(f32, f32, f32); 3] = [
            (50.0, 0.00, 0.16),
            (57.0, 0.13, 0.16),
            (62.0, 0.26, 0.38),
        ];
        for &(midi, delay, dur) in &NOTES {
            let s = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(DutyCycle::D50),
                    PitchEnv::constant(midi_to_hz(midi) * pitch),
                    VolumeEnv::note(0.005, 0.06, 0.7, 0.12),
                    dur,
                    0.22,
                    s,
                )
                .with_pan(0.0)
                .with_delay(delay),
            );
        }
        let sb = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Triangle,
                PitchEnv::constant(midi_to_hz(38.0) * pitch),
                VolumeEnv::note(0.01, 0.15, 0.7, 0.18),
                0.55,
                0.30,
                sb,
            )
            .with_pan(0.0),
        );
    }

    fn play_run_victory(&mut self) {
        const LEAD: [(f32, f32, f32); 7] = [
            (74.0, 0.00, 0.11),
            (74.0, 0.12, 0.11),
            (74.0, 0.24, 0.11),
            (78.0, 0.36, 0.22),
            (76.0, 0.60, 0.14),
            (78.0, 0.76, 0.14),
            (86.0, 0.92, 0.58),
        ];
        const HARM: [(f32, f32, f32); 4] = [
            (69.0, 0.00, 0.34),
            (74.0, 0.36, 0.22),
            (73.0, 0.60, 0.30),
            (81.0, 0.92, 0.58),
        ];
        const BASS: [(f32, f32, f32); 4] = [
            (50.0, 0.00, 0.34),
            (47.0, 0.36, 0.22),
            (45.0, 0.60, 0.30),
            (50.0, 0.92, 0.58),
        ];

        for &(midi, delay, dur) in &LEAD {
            let s = self.next_seed();
            let vib = if dur > 0.4 { 6.5 } else { 0.0 };
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(DutyCycle::D25),
                    PitchEnv::constant(midi_to_hz(midi)).with_vibrato(vib, 16.0),
                    VolumeEnv::note(0.004, 0.06, 0.75, 0.08),
                    dur,
                    0.22,
                    s,
                )
                .with_pan(0.0)
                .with_delay(delay),
            );
        }
        for &(midi, delay, dur) in &HARM {
            let s = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(DutyCycle::D50),
                    PitchEnv::constant(midi_to_hz(midi)),
                    VolumeEnv::note(0.005, 0.08, 0.65, 0.08),
                    dur,
                    0.15,
                    s,
                )
                .with_pan(0.0)
                .with_delay(delay),
            );
        }
        for &(midi, delay, dur) in &BASS {
            let s = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Triangle,
                    PitchEnv::constant(midi_to_hz(midi)),
                    VolumeEnv::note(0.004, 0.04, 0.85, 0.06),
                    dur,
                    0.30,
                    s,
                )
                .with_pan(0.0)
                .with_delay(delay),
            );
        }
        for &delay in &[0.0, 0.24, 0.36, 0.92] {
            let s = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Noise { periodic: false },
                    PitchEnv::sweep(5400.0, 1400.0, PitchCurve::Linear),
                    VolumeEnv::percussive(0.001, 0.01, 0.075),
                    0.09,
                    0.16,
                    s,
                )
                .with_pan(0.0)
                .with_delay(delay),
            );
        }
    }
}

/// Continuous stereo synthesizer for held spell channels (`ShockBeam`, `CryoBeam`, `Flamethrower`).
struct ChannelSynth {
    active_kind: Option<ChannelKind>,
    last_kind: ChannelKind,
    env: f32,
    pan: f32,
    target_pan: f32,
    /// `f64` LFO clock wrapped cleanly modulo `2.0s` (exact integer cycles for all beam LFOs).
    time: f64,
    osc_a: NesOsc,
    osc_b: NesOsc,
    noise_main: LfsrNoise,
    noise_crackle: LfsrNoise,
    lp_state: f32,
    cryo_lp_alpha: f32,
    pan_smooth_alpha: f32,
}

impl ChannelSynth {
    fn new(sample_rate: f32) -> Self {
        let mut s = Self {
            active_kind: None,
            last_kind: ChannelKind::ShockBeam,
            env: 0.0,
            pan: 0.0,
            target_pan: 0.0,
            time: 0.0,
            osc_a: NesOsc::new(0x1357),
            osc_b: NesOsc::new(0x2468),
            noise_main: LfsrNoise::new(0x6B1D),
            noise_crackle: LfsrNoise::new(0x3F91),
            lp_state: 0.0,
            cryo_lp_alpha: 0.35,
            pan_smooth_alpha: 0.005,
        };
        s.set_sample_rate(sample_rate);
        s
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(8000.0);
        let tau = std::f32::consts::TAU;
        self.cryo_lp_alpha = (tau * 3800.0 / (tau * 3800.0 + sr)).clamp(0.01, 1.0);
        self.pan_smooth_alpha = (1.0 - (-25.0 / sr).exp()).clamp(0.0005, 1.0);
    }

    fn reset(&mut self) {
        self.active_kind = None;
        self.env = 0.0;
        self.lp_state = 0.0;
    }

    fn set_kind_and_pan(&mut self, kind: Option<ChannelKind>, pan: f32) {
        if let Some(k) = kind {
            if self.active_kind != Some(k) && self.last_kind != k {
                self.lp_state = 0.0;
                self.env = self.env.min(0.15);
            }
            self.last_kind = k;
        }
        self.active_kind = kind;
        self.target_pan = if pan.is_finite() {
            pan.clamp(-MAX_PAN, MAX_PAN)
        } else {
            0.0
        };
    }

    #[inline]
    fn is_sounding(&self) -> bool {
        self.env > 0.0005
    }

    fn advance_muted(&mut self, dt_total: f32) {
        self.time = (self.time + dt_total as f64).rem_euclid(2.0);
        if self.active_kind.is_none() {
            self.env = 0.0;
            self.lp_state = 0.0;
        }
    }

    #[inline]
    fn next_stereo(&mut self, sample_rate: f32) -> (f32, f32) {
        let target = if self.active_kind.is_some() { 1.0 } else { 0.0 };
        let dt = 1.0 / sample_rate;
        let rate = if target > self.env { 45.0 } else { 22.0 };
        self.env = flush_denormal(self.env + (target - self.env) * (rate * dt).min(1.0));
        if self.env < 0.0005 && target == 0.0 {
            self.env = 0.0;
            return (0.0, 0.0);
        }

        self.pan += (self.target_pan - self.pan) * self.pan_smooth_alpha;
        self.time += 1.0 / (sample_rate as f64);
        if self.time >= 2.0 {
            self.time -= 2.0;
        }
        let kind = self.active_kind.unwrap_or(self.last_kind);

        let raw = match kind {
            ChannelKind::ShockBeam => {
                let flutter = (self.time * 34.0 * TAU_F64).sin() as f32;
                let jitter = ((self.time * 13.0 * TAU_F64).sin() as f32) * 28.0;
                let fa = 240.0 + flutter * 42.0 + jitter;
                let fb = 362.0 - flutter * 35.0;
                let pa = self
                    .osc_a
                    .next_sample(Waveform::Pulse(DutyCycle::D12_5), fa, sample_rate);
                let pb = self
                    .osc_b
                    .next_sample(Waveform::Pulse(DutyCycle::D25), fb, sample_rate);
                let crackle =
                    self.noise_crackle
                        .next_sample(3400.0 + flutter * 900.0, sample_rate, true);
                let gate = if (self.time * 22.0 * TAU_F64).sin() > 0.35 {
                    0.28
                } else {
                    0.08
                };
                pa * 0.14 + pb * 0.11 + crackle * gate
            }
            ChannelKind::CryoBeam => {
                let trem = 0.65 + 0.35 * ((self.time * 14.0 * TAU_F64).sin() as f32);
                let shimmer = ((self.time * 7.5 * TAU_F64).sin() as f32) * 18.0;
                let p1 = self.osc_a.next_sample(
                    Waveform::Pulse(DutyCycle::D12_5),
                    1174.66 + shimmer,
                    sample_rate,
                );
                let p2 = self.osc_b.next_sample(
                    Waveform::Pulse(DutyCycle::D25),
                    1760.0 - shimmer * 0.7,
                    sample_rate,
                );
                let hiss = self.noise_main.next_sample(9600.0, sample_rate, false);
                self.lp_state = flush_denormal(self.lp_state + self.cryo_lp_alpha * (hiss - self.lp_state));
                (p1 * 0.11 + p2 * 0.08) * trem + self.lp_state * 0.10
            }
            ChannelKind::Flamethrower => {
                let flicker = 0.5 + 0.5 * ((self.time * 11.0 * TAU_F64).sin() as f32);
                let roar_raw = self.noise_main.next_sample(
                    1650.0 + flicker * 850.0,
                    sample_rate,
                    false,
                );
                let cutoff = 680.0 + flicker * 520.0;
                let tau = std::f32::consts::TAU;
                let alpha = (tau * cutoff / (tau * cutoff + sample_rate)).clamp(0.005, 1.0);
                self.lp_state = flush_denormal(self.lp_state + alpha * (roar_raw - self.lp_state));

                let rumble = self.osc_a.next_sample(
                    Waveform::Triangle,
                    68.0 + flicker * 14.0,
                    sample_rate,
                );

                let pop_noise = self.noise_crackle.next_sample(6400.0, sample_rate, false);
                let crackle_env = (((self.time * 29.0 * TAU_F64).sin()
                    * (self.time * 17.0 * TAU_F64).cos()) as f32)
                    .max(0.0);
                let pop = if crackle_env > 0.72 {
                    pop_noise * 0.14
                } else {
                    0.0
                };

                self.lp_state * 0.28 + rumble * 0.11 + pop
            }
        };

        let mono = raw * self.env;
        let (pl, pr) = constant_power_pan(self.pan);
        (mono * pl, mono * pr)
    }
}
