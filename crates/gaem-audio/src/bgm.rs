//! Procedural stereo 8-bit dark-fantasy "Midnight Crypt" BGM sequencer.
//!
//! 4 NES APU-style channels with narrow stereo placement (bass/kick centered):
//! - Pulse 1: PolyBLEP lead melody (25%/50% duty with subtle vibrato, A/B/A/C phrases)
//! - Pulse 2: PolyBLEP crypt arpeggio / counter-harmony (intensity-layered density)
//! - Triangle: 4-bit quantized walking crypt bassline (centered)
//! - Noise + Tri: LFSR hi-hat / snare / kick percussion (kick centered)
//!
//! Musical transitions driven by an exact integer `u64` sample clock (44.1kHz & 48kHz exact):
//! - `CryptCalm -> Combat`: beat-quantized (next quarter-note beat) + crisp combat stinger
//! - `Combat -> CryptCalm`: ~3.5s hysteresis + bar-quantized on outgoing Combat grid
//! - `Any -> Boss` / `Boss -> Any`: bar-quantized on outgoing grid

use std::f32::consts::TAU;

use crate::osc::{constant_power_pan, midi_to_hz, DutyCycle, LfsrNoise, NesOsc, Waveform};

const STEPS_PER_PATTERN: usize = 64; // 4 bars of 16th notes
const STEPS_PER_BEAT: usize = 4;
const STEPS_PER_BAR: usize = 16;
const REST: i8 = -1;

/// Percussion hit types on each 16th-note step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PercHit {
    None,
    Hat,
    Snare,
    Kick,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BgmMode {
    CryptCalm,
    Combat,
    Boss,
}

struct Motif {
    bpm: f64,
    lead_duty: DutyCycle,
    arp_duty: DutyCycle,
    lead_gain: f32,
    arp_gain: f32,
    bass_gain: f32,
    perc_gain: f32,
    lead: &'static [i8; STEPS_PER_PATTERN],
    arp: &'static [i8; STEPS_PER_PATTERN],
    bass: &'static [i8; STEPS_PER_PATTERN],
    perc: &'static [PercHit; STEPS_PER_PATTERN],
}

// ============================================================================
// Motif 1: Hub / Puzzle — Moody D-minor Midnight Crypt (104 BPM)
// ============================================================================

const CALM_LEAD: [i8; STEPS_PER_PATTERN] = [
    // Bar 1 (Dm): haunting sparse gothic phrase
    74, REST, REST, REST, 77, REST, 76, REST, 74, REST, REST, REST, 69, REST, REST, REST,
    // Bar 2 (Bb -> A): downward sigh
    70, REST, REST, REST, 74, REST, 72, REST, 69, REST, REST, REST, REST, REST, 67, REST,
    // Bar 3 (Gm -> Dm): rising curiosity
    69, REST, REST, 70, 74, REST, 77, REST, 81, REST, REST, REST, 79, REST, 77, REST,
    // Bar 4 (A7 -> Dm): eerie harmonic minor cadence (C#5!)
    76, REST, REST, REST, 73, REST, REST, REST, 74, REST, REST, REST, REST, REST, REST, REST,
];

const CALM_ARP: [i8; STEPS_PER_PATTERN] = [
    // Bar 1 (Dm)
    62, REST, 65, REST, 69, REST, 65, REST, 62, REST, 65, REST, 69, REST, 74, REST,
    // Bar 2 (Bb -> A)
    58, REST, 62, REST, 65, REST, 62, REST, 57, REST, 61, REST, 64, REST, 61, REST,
    // Bar 3 (Gm -> Dm)
    55, REST, 58, REST, 62, REST, 58, REST, 62, REST, 65, REST, 69, REST, 65, REST,
    // Bar 4 (A7 -> Dm)
    57, REST, 61, REST, 64, REST, 67, REST, 62, REST, 65, REST, 69, REST, 65, REST,
];

const CALM_BASS: [i8; STEPS_PER_PATTERN] = [
    50, REST, REST, REST, 50, REST, 53, REST, 57, REST, REST, REST, 53, REST, 52, REST,
    46, REST, REST, REST, 50, REST, 48, REST, 45, REST, REST, REST, 49, REST, 45, REST,
    43, REST, REST, REST, 46, REST, 48, REST, 50, REST, REST, REST, 53, REST, 50, REST,
    45, REST, REST, REST, 49, REST, 52, REST, 50, REST, REST, REST, 45, REST, REST, REST,
];

const CALM_PERC: [PercHit; STEPS_PER_PATTERN] = [
    PercHit::Kick, PercHit::None, PercHit::None, PercHit::None,
    PercHit::Hat,  PercHit::None, PercHit::None, PercHit::None,
    PercHit::None, PercHit::None, PercHit::Hat,  PercHit::None,
    PercHit::Snare, PercHit::None, PercHit::None, PercHit::None,

    PercHit::Kick, PercHit::None, PercHit::None, PercHit::None,
    PercHit::Hat,  PercHit::None, PercHit::None, PercHit::None,
    PercHit::None, PercHit::None, PercHit::Hat,  PercHit::None,
    PercHit::Snare, PercHit::None, PercHit::Hat,  PercHit::None,

    PercHit::Kick, PercHit::None, PercHit::None, PercHit::None,
    PercHit::Hat,  PercHit::None, PercHit::None, PercHit::None,
    PercHit::Kick, PercHit::None, PercHit::Hat,  PercHit::None,
    PercHit::Snare, PercHit::None, PercHit::None, PercHit::None,

    PercHit::Kick, PercHit::None, PercHit::None, PercHit::None,
    PercHit::Hat,  PercHit::None, PercHit::Hat,  PercHit::None,
    PercHit::Snare, PercHit::None, PercHit::None, PercHit::None,
    PercHit::Hat,  PercHit::None, PercHit::None, PercHit::None,
];

// ============================================================================
// Motif 2: Combat — Driving Dark-Fantasy Crypt Action (146 BPM)
// ============================================================================

const COMBAT_LEAD: [i8; STEPS_PER_PATTERN] = [
    74, REST, 74, 77, 81, REST, 79, 77, 76, REST, 74, REST, 69, REST, 72, REST,
    70, REST, 70, 74, 77, REST, 76, 74, 72, REST, 76, REST, 79, REST, 76, REST,
    81, REST, 81, 82, 81, REST, 79, 77, 74, REST, 77, 79, 77, REST, 74, 70,
    73, REST, 76, REST, 81, REST, 79, 76, 74, REST, REST, 73, 74, REST, REST, REST,
];

const COMBAT_ARP: [i8; STEPS_PER_PATTERN] = [
    62, 65, 69, 65, 62, 65, 69, 74, 62, 65, 69, 65, 62, 65, 69, 65,
    58, 62, 65, 62, 58, 62, 65, 70, 60, 64, 67, 64, 60, 64, 67, 72,
    62, 65, 69, 74, 62, 65, 69, 65, 55, 58, 62, 67, 55, 58, 62, 58,
    57, 61, 64, 69, 57, 61, 64, 67, 62, 65, 69, 74, 69, 65, 62, REST,
];

const COMBAT_BASS: [i8; STEPS_PER_PATTERN] = [
    50, REST, 62, REST, 50, REST, 62, REST, 50, REST, 57, REST, 53, REST, 50, REST,
    46, REST, 58, REST, 46, REST, 58, REST, 48, REST, 60, REST, 48, REST, 55, REST,
    50, REST, 62, REST, 53, REST, 57, REST, 43, REST, 55, REST, 46, REST, 50, REST,
    45, REST, 57, REST, 49, REST, 52, REST, 50, REST, 50, REST, 45, REST, 48, REST,
];

const COMBAT_PERC: [PercHit; STEPS_PER_PATTERN] = [
    PercHit::Kick, PercHit::None, PercHit::Hat, PercHit::None,
    PercHit::Snare, PercHit::None, PercHit::Hat, PercHit::None,
    PercHit::Kick, PercHit::None, PercHit::Kick, PercHit::None,
    PercHit::Snare, PercHit::None, PercHit::Hat, PercHit::Hat,

    PercHit::Kick, PercHit::None, PercHit::Hat, PercHit::None,
    PercHit::Snare, PercHit::None, PercHit::Hat, PercHit::None,
    PercHit::Kick, PercHit::None, PercHit::Hat, PercHit::Kick,
    PercHit::Snare, PercHit::None, PercHit::Hat, PercHit::None,

    PercHit::Kick, PercHit::None, PercHit::Hat, PercHit::None,
    PercHit::Snare, PercHit::None, PercHit::Hat, PercHit::None,
    PercHit::Kick, PercHit::Kick, PercHit::Hat, PercHit::None,
    PercHit::Snare, PercHit::None, PercHit::Hat, PercHit::Hat,

    PercHit::Kick, PercHit::None, PercHit::Hat, PercHit::None,
    PercHit::Snare, PercHit::None, PercHit::Kick, PercHit::None,
    PercHit::Snare, PercHit::None, PercHit::Snare, PercHit::None,
    PercHit::Snare, PercHit::Hat, PercHit::Kick, PercHit::None,
];

// ============================================================================
// Motif 3: Boss — The Reliquary Lich (172 BPM, urgent harmonic minor + dim7)
// ============================================================================

const BOSS_LEAD: [i8; STEPS_PER_PATTERN] = [
    74, 77, 81, REST, 82, 81, 77, 74, 81, REST, 85, REST, 86, REST, 85, 81,
    80, REST, 77, 80, 83, REST, 80, 77, 76, REST, 73, 76, 81, REST, 79, 76,
    82, 81, 79, 77, 79, 77, 74, 70, 74, 77, 81, 82, 81, REST, 79, 77,
    76, 77, 76, 73, 76, 81, 85, 81, 86, REST, 85, 86, 81, REST, REST, REST,
];

const BOSS_ARP: [i8; STEPS_PER_PATTERN] = [
    62, 69, 65, 69, 62, 69, 74, 69, 62, 69, 65, 69, 61, 69, 64, 69,
    56, 62, 59, 65, 56, 62, 68, 62, 57, 61, 64, 69, 57, 61, 67, 64,
    55, 58, 62, 67, 55, 58, 62, 58, 58, 62, 65, 70, 57, 61, 64, 69,
    57, 64, 61, 64, 57, 64, 69, 64, 62, 65, 69, 74, 69, 65, 62, 69,
];

const BOSS_BASS: [i8; STEPS_PER_PATTERN] = [
    50, 50, 62, 50, 50, 50, 62, 53, 50, 50, 57, 50, 49, 49, 61, 49,
    44, 44, 56, 44, 47, 47, 59, 47, 45, 45, 57, 45, 45, 48, 49, 52,
    43, 43, 55, 43, 46, 46, 58, 46, 46, 46, 58, 46, 45, 45, 57, 45,
    45, 45, 57, 49, 52, 52, 57, 55, 50, 50, 62, 57, 53, 50, 48, 45,
];

const BOSS_PERC: [PercHit; STEPS_PER_PATTERN] = [
    PercHit::Kick, PercHit::Hat, PercHit::Kick, PercHit::Hat,
    PercHit::Snare, PercHit::Hat, PercHit::Kick, PercHit::Hat,
    PercHit::Kick, PercHit::Hat, PercHit::Kick, PercHit::Hat,
    PercHit::Snare, PercHit::Hat, PercHit::Snare, PercHit::Hat,

    PercHit::Kick, PercHit::Hat, PercHit::Kick, PercHit::Hat,
    PercHit::Snare, PercHit::Hat, PercHit::Kick, PercHit::Hat,
    PercHit::Kick, PercHit::Kick, PercHit::Snare, PercHit::Hat,
    PercHit::Snare, PercHit::Hat, PercHit::Kick, PercHit::Hat,

    PercHit::Kick, PercHit::Hat, PercHit::Kick, PercHit::Hat,
    PercHit::Snare, PercHit::Hat, PercHit::Kick, PercHit::Hat,
    PercHit::Kick, PercHit::Hat, PercHit::Kick, PercHit::Kick,
    PercHit::Snare, PercHit::Hat, PercHit::Snare, PercHit::Hat,

    PercHit::Kick, PercHit::Hat, PercHit::Snare, PercHit::Hat,
    PercHit::Kick, PercHit::Snare, PercHit::Kick, PercHit::Snare,
    PercHit::Kick, PercHit::Hat, PercHit::Snare, PercHit::Hat,
    PercHit::Snare, PercHit::Snare, PercHit::Kick, PercHit::Snare,
];

fn motif_for(mode: BgmMode) -> Motif {
    match mode {
        BgmMode::CryptCalm => Motif {
            bpm: 104.0,
            lead_duty: DutyCycle::D50,
            arp_duty: DutyCycle::D12_5,
            lead_gain: 0.13,
            arp_gain: 0.070,
            bass_gain: 0.18,
            perc_gain: 0.055,
            lead: &CALM_LEAD,
            arp: &CALM_ARP,
            bass: &CALM_BASS,
            perc: &CALM_PERC,
        },
        BgmMode::Combat => Motif {
            bpm: 146.0,
            lead_duty: DutyCycle::D25,
            arp_duty: DutyCycle::D12_5,
            lead_gain: 0.145,
            arp_gain: 0.080,
            bass_gain: 0.20,
            perc_gain: 0.090,
            lead: &COMBAT_LEAD,
            arp: &COMBAT_ARP,
            bass: &COMBAT_BASS,
            perc: &COMBAT_PERC,
        },
        BgmMode::Boss => Motif {
            bpm: 172.0,
            lead_duty: DutyCycle::D25,
            arp_duty: DutyCycle::D12_5,
            lead_gain: 0.155,
            arp_gain: 0.090,
            bass_gain: 0.22,
            perc_gain: 0.100,
            lead: &BOSS_LEAD,
            arp: &BOSS_ARP,
            bass: &BOSS_BASS,
            perc: &BOSS_PERC,
        },
    }
}

/// Toggleable procedural stereo 8-bit Midnight Crypt BGM sequencer.
pub struct BgmSequencer {
    sample_rate: f32,
    enabled: bool,
    mode: BgmMode,
    desired_mode: BgmMode,
    pending_mode: Option<BgmMode>,
    /// Number of samples remaining in the ~3.5s Combat -> Calm hysteresis countdown.
    calm_hysteresis_remaining: u64,
    intensity: u8,
    master_env: f32,

    // Exact integer Q16.16 step clock (zero float drift across hours of play, exact 44.1/48kHz tempo).
    sample_clock: u64,
    step_accum_q16: u64,
    step_len_q16: u64,
    step_index: usize,
    /// A/B/A/C phrase counter (0=A, 1=B, 2=A, 3=C).
    phrase_index: u8,

    // Crisp combat-entry stinger voice (played when Calm -> Combat snaps on beat).
    stinger_osc_a: NesOsc,
    stinger_osc_b: NesOsc,
    stinger_env: f32,
    stinger_age: f32,

    // Lead channel
    lead_osc: NesOsc,
    lead_hz: f32,
    lead_env: f32,
    lead_age: f32,

    // Arpeggio / harmony channel
    arp_osc: NesOsc,
    arp_hz: f32,
    arp_env: f32,
    arp_age: f32,

    // Extra intensity sparkle channel (high octave counter-arp during chaotic combat)
    extra_arp_osc: NesOsc,
    extra_arp_hz: f32,
    extra_arp_env: f32,
    extra_arp_age: f32,

    // Triangle bassline channel
    bass_osc: NesOsc,
    bass_hz: f32,
    bass_env: f32,
    bass_age: f32,

    // Percussion channel
    perc_noise: LfsrNoise,
    perc_tri: NesOsc,
    perc_kind: PercHit,
    perc_age: f32,
    perc_dur: f32,
    kick_hz: f32,
    kick_mul: f32,

    // Precomputed per-sample decay multipliers
    lead_decay_mul: f32,
    arp_decay_mul: f32,
    bass_decay_mul: f32,
    stinger_decay_mul: f32,
    master_ramp_alpha: f32,
    // Precomputed stereo pan gains (narrow phone-friendly stereo; bass/kick centered).
    lead_pan: (f32, f32),
    arp_pan: (f32, f32),
    extra_arp_pan: (f32, f32),
    perc_pan: (f32, f32),
    center_pan: (f32, f32),
}

impl Default for BgmSequencer {
    fn default() -> Self {
        Self::new(44100.0)
    }
}

impl BgmSequencer {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut seq = Self {
            sample_rate: sr,
            enabled: true,
            mode: BgmMode::CryptCalm,
            desired_mode: BgmMode::CryptCalm,
            pending_mode: None,
            calm_hysteresis_remaining: 0,
            intensity: 0,
            master_env: 1.0,
            sample_clock: 0,
            step_accum_q16: 0,
            step_len_q16: 1,
            step_index: 0,
            phrase_index: 0,
            stinger_osc_a: NesOsc::new(0x7111),
            stinger_osc_b: NesOsc::new(0x7222),
            stinger_env: 0.0,
            stinger_age: 1.0,
            lead_osc: NesOsc::new(0x1111),
            lead_hz: 0.0,
            lead_env: 0.0,
            lead_age: 0.0,
            arp_osc: NesOsc::new(0x2222),
            arp_hz: 0.0,
            arp_env: 0.0,
            arp_age: 0.0,
            extra_arp_osc: NesOsc::new(0x2999),
            extra_arp_hz: 0.0,
            extra_arp_env: 0.0,
            extra_arp_age: 0.0,
            bass_osc: NesOsc::new(0x3333),
            bass_hz: 0.0,
            bass_env: 0.0,
            bass_age: 0.0,
            perc_noise: LfsrNoise::new(0x4444),
            perc_tri: NesOsc::new(0x5555),
            perc_kind: PercHit::None,
            perc_age: 1.0,
            perc_dur: 0.05,
            kick_hz: 148.0,
            kick_mul: 1.0,
            lead_decay_mul: 1.0,
            arp_decay_mul: 1.0,
            bass_decay_mul: 1.0,
            stinger_decay_mul: 1.0,
            master_ramp_alpha: 0.001,
            lead_pan: constant_power_pan(-0.14),
            arp_pan: constant_power_pan(0.18),
            extra_arp_pan: constant_power_pan(-0.24),
            perc_pan: constant_power_pan(0.10),
            center_pan: constant_power_pan(0.0),
        };
        seq.recompute_rates();
        seq.trigger_step(0);
        seq
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(8000.0);
        if (sr - self.sample_rate).abs() < 0.5 {
            return;
        }
        // Preserve fractional progress through current step across sample-rate changes.
        let prev_frac = if self.step_len_q16 > 0 {
            (self.step_accum_q16 as f64) / (self.step_len_q16 as f64)
        } else {
            0.0
        };
        let prev_hyst_secs = self.calm_hysteresis_remaining as f64 / self.sample_rate as f64;
        self.sample_rate = sr;
        self.recompute_rates();
        self.step_accum_q16 = (prev_frac.clamp(0.0, 0.9999) * self.step_len_q16 as f64) as u64;
        self.calm_hysteresis_remaining = (prev_hyst_secs * sr as f64).round() as u64;
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub fn current_mode(&self) -> BgmMode {
        self.mode
    }

    pub fn step_index(&self) -> usize {
        self.step_index
    }

    pub fn sample_clock(&self) -> u64 {
        self.sample_clock
    }

    /// Set combat intensity based on active enemies (`0 = calm/low`, `1 = 2..4 foes`, `2 = 5+ foes`).
    pub fn set_intensity(&mut self, active_enemies: u8) {
        self.intensity = if active_enemies >= 5 {
            2
        } else if active_enemies >= 2 {
            1
        } else {
            0
        };
    }

    pub fn set_mode(&mut self, next: BgmMode) {
        self.desired_mode = next;
        if self.mode == next {
            // Re-entering current mode cancels any pending transition or calm countdown.
            self.pending_mode = None;
            self.calm_hysteresis_remaining = 0;
            return;
        }

        match (self.mode, next) {
            (BgmMode::Combat, BgmMode::CryptCalm) => {
                // ~3.5s hysteresis before dropping Combat -> Calm so brief lulls between kills
                // never flip-flop the soundtrack.
                if self.pending_mode != Some(BgmMode::CryptCalm)
                    && self.calm_hysteresis_remaining == 0
                {
                    self.calm_hysteresis_remaining = (3.5 * self.sample_rate as f64).round() as u64;
                }
            }
            _ => {
                // Calm -> Combat (beat-quantized) or any -> Boss / Boss -> any (bar-quantized).
                self.calm_hysteresis_remaining = 0;
                self.pending_mode = Some(next);
            }
        }
    }

    fn recompute_rates(&mut self) {
        let sr = self.sample_rate as f64;
        let motif = motif_for(self.mode);
        let step_secs = 60.0 / (motif.bpm * 4.0);
        self.step_len_q16 = ((step_secs * sr) * 65536.0).round().max(65536.0) as u64;

        let dt = 1.0 / self.sample_rate;
        let (lead_decay, arp_decay, bass_decay) = match self.mode {
            BgmMode::CryptCalm => (3.0_f32, 7.5_f32, 2.8_f32),
            BgmMode::Combat => (4.8_f32, 11.5_f32, 5.5_f32),
            BgmMode::Boss => (6.0_f32, 13.5_f32, 6.8_f32),
        };
        self.lead_decay_mul = (-lead_decay * dt).exp();
        self.arp_decay_mul = (-arp_decay * dt).exp();
        self.bass_decay_mul = (-bass_decay * dt).exp();
        self.stinger_decay_mul = (-9.5 * dt).exp();
        self.kick_mul = (38.0_f32 / 148.0).powf(dt / 0.075);
        self.master_ramp_alpha = (1.0 - (-100.0 * dt).exp()).clamp(0.0005, 1.0);
    }

    fn apply_mode_swap(&mut self, next: BgmMode) {
        let prev = self.mode;
        self.mode = next;
        self.pending_mode = None;
        self.calm_hysteresis_remaining = 0;
        self.step_index = 0;
        self.phrase_index = 0;
        self.step_accum_q16 = 0;
        self.recompute_rates();

        // Crisp baroque-NES combat stinger when snapping from Calm -> Combat on the beat.
        if prev == BgmMode::CryptCalm && next == BgmMode::Combat {
            self.stinger_env = 1.0;
            self.stinger_age = 0.0;
            self.stinger_osc_a.reset_phase();
            self.stinger_osc_b.reset_phase();
        }

        self.trigger_step(0);
    }

    fn trigger_step(&mut self, step: usize) {
        let motif = motif_for(self.mode);
        let idx = step % STEPS_PER_PATTERN;
        let phrase = self.phrase_index % 4; // 0=A, 1=B, 2=A, 3=C

        // Phrase variation (A/B/A/C): subtle melodic turns & octave flourishes in B and C bars 3-4.
        let mut lead_note = motif.lead[idx];
        if lead_note >= 0 {
            if phrase == 1 && idx >= 32 && idx < 48 {
                // B-phrase lifts bar 3 a minor 3rd/4th harmoniously on accented beats.
                if idx % 4 == 0 {
                    lead_note = (lead_note + 3).min(90);
                }
            } else if phrase == 3 && idx >= 48 {
                // C-phrase adds a dramatic upper-octave climax pickup on bar 4.
                if idx == 48 || idx == 52 || idx == 56 {
                    lead_note = (lead_note + 12).min(93);
                }
            }
            self.lead_hz = midi_to_hz(lead_note as f32);
            self.lead_env = 1.0;
            self.lead_age = 0.0;
        }

        let mut arp_note = motif.arp[idx];
        // Intensity layer 1+: fill offbeat rests in Calm/Combat arps for driving energy.
        if arp_note < 0 && self.intensity >= 1 && idx % 2 == 1 {
            let prev = motif.arp[idx.saturating_sub(1)];
            if prev >= 0 {
                arp_note = prev + 7; // crisp 5th harmonic fill
            }
        }
        if arp_note >= 0 {
            self.arp_hz = midi_to_hz(arp_note as f32);
            self.arp_env = 1.0;
            self.arp_age = 0.0;
        }

        // Intensity layer 2 (or Boss with intensity >= 1): high-octave counter-arpeggio sparkle.
        let active_sparkle = (self.mode == BgmMode::Combat && self.intensity >= 2)
            || (self.mode == BgmMode::Boss && self.intensity >= 1);
        if active_sparkle && arp_note >= 0 && (idx % 2 == 0) {
            let oct_shift = if phrase == 3 { 19 } else { 12 };
            self.extra_arp_hz = midi_to_hz((arp_note + oct_shift).min(96) as f32);
            self.extra_arp_env = 0.85;
            self.extra_arp_age = 0.0;
        }

        let bass_note = motif.bass[idx];
        if bass_note >= 0 {
            self.bass_hz = midi_to_hz(bass_note as f32);
            self.bass_env = 1.0;
            self.bass_age = 0.0;
        }

        let mut perc = motif.perc[idx];
        // Intensity & C-phrase percussion layering.
        if perc == PercHit::None {
            if self.mode != BgmMode::CryptCalm && self.intensity >= 1 && (idx % 2 == 1) {
                perc = PercHit::Hat;
            }
            if (self.intensity >= 2 || phrase == 3) && idx >= 60 && idx % 2 == 0 {
                perc = PercHit::Snare;
            }
        }
        if perc != PercHit::None {
            self.perc_kind = perc;
            self.perc_age = 0.0;
            self.perc_dur = match perc {
                PercHit::Hat => 0.030,
                PercHit::Snare => 0.082,
                PercHit::Kick => 0.075,
                PercHit::None => 0.01,
            };
            if perc == PercHit::Kick {
                self.kick_hz = 148.0;
                self.kick_mul = (38.0_f32 / 148.0).powf(1.0 / (self.perc_dur * self.sample_rate));
            }
        }
    }

    /// Render a single stereo `(L, R)` BGM sample.
    #[inline]
    pub fn next_stereo(&mut self) -> (f32, f32) {
        let sr = self.sample_rate;
        let dt = 1.0 / sr;
        self.sample_clock = self.sample_clock.wrapping_add(1);

        // Smooth enable/disable ramp (~30ms) so toggling BGM never clicks.
        let target_master = if self.enabled { 1.0 } else { 0.0 };
        self.master_env += (target_master - self.master_env) * self.master_ramp_alpha;
        if self.master_env < 0.0005 && !self.enabled {
            self.master_env = 0.0;
            return (0.0, 0.0);
        }

        // Advance Combat -> Calm ~3.5s hysteresis timer using exact sample count.
        if self.calm_hysteresis_remaining > 0 {
            self.calm_hysteresis_remaining -= 1;
            if self.calm_hysteresis_remaining == 0 && self.desired_mode == BgmMode::CryptCalm {
                self.pending_mode = Some(BgmMode::CryptCalm);
            }
        }

        // Exact integer Q16.16 step clock advancement.
        self.step_accum_q16 += 65536;
        if self.step_accum_q16 >= self.step_len_q16 {
            self.step_accum_q16 -= self.step_len_q16;
            let next_step = (self.step_index + 1) % STEPS_PER_PATTERN;
            if next_step == 0 {
                self.phrase_index = self.phrase_index.wrapping_add(1) % 4;
            }

            // Check musical transition quantization boundaries on the outgoing grid.
            if let Some(next_mode) = self.pending_mode {
                let on_beat = next_step % STEPS_PER_BEAT == 0;
                let on_bar = next_step % STEPS_PER_BAR == 0;
                let should_swap = match (self.mode, next_mode) {
                    (BgmMode::CryptCalm, BgmMode::Combat) => on_beat,
                    _ => on_bar,
                };
                if should_swap {
                    self.apply_mode_swap(next_mode);
                } else {
                    self.step_index = next_step;
                    self.trigger_step(next_step);
                }
            } else {
                self.step_index = next_step;
                self.trigger_step(next_step);
            }
        }

        let motif = motif_for(self.mode);
        let mut out_l = 0.0_f32;
        let mut out_r = 0.0_f32;

        // 1. Lead pulse voice (PolyBLEP + delayed vibrato + 2ms de-click attack).
        self.lead_age += dt;
        self.lead_env *= self.lead_decay_mul;
        if self.lead_hz > 0.0 && self.lead_env > 0.003 {
            let atk = (self.lead_age * 500.0).min(1.0);
            let vib_amt = ((self.lead_age - 0.12).max(0.0) * 6.0).min(1.0);
            let vib = (self.lead_age * 6.2 * TAU).sin() * 0.008 * vib_amt;
            let hz = self.lead_hz * (1.0 + vib);
            let s = self
                .lead_osc
                .next_sample(Waveform::Pulse(motif.lead_duty), hz, sr)
                * self.lead_env
                * atk
                * motif.lead_gain;
            out_l += s * self.lead_pan.0;
            out_r += s * self.lead_pan.1;
        }

        // 2. Arpeggio pulse voice (staccato crypt harpsichord feel).
        self.arp_age += dt;
        self.arp_env *= self.arp_decay_mul;
        if self.arp_hz > 0.0 && self.arp_env > 0.003 {
            let atk = (self.arp_age * 500.0).min(1.0);
            let s = self
                .arp_osc
                .next_sample(Waveform::Pulse(motif.arp_duty), self.arp_hz, sr)
                * self.arp_env
                * atk
                * motif.arp_gain;
            out_l += s * self.arp_pan.0;
            out_r += s * self.arp_pan.1;
        }

        // 2b. High-intensity counter-arpeggio sparkle.
        self.extra_arp_age += dt;
        self.extra_arp_env *= self.arp_decay_mul;
        if self.extra_arp_hz > 0.0 && self.extra_arp_env > 0.003 {
            let atk = (self.extra_arp_age * 500.0).min(1.0);
            let s = self
                .extra_arp_osc
                .next_sample(Waveform::Pulse(DutyCycle::D12_5), self.extra_arp_hz, sr)
                * self.extra_arp_env
                * atk
                * (motif.arp_gain * 0.55);
            out_l += s * self.extra_arp_pan.0;
            out_r += s * self.extra_arp_pan.1;
        }

        // 3. 4-bit Triangle walking crypt bassline (strictly centered).
        self.bass_age += dt;
        self.bass_env *= self.bass_decay_mul;
        if self.bass_hz > 0.0 && self.bass_env > 0.004 {
            let atk = (self.bass_age * 500.0).min(1.0);
            let s = self
                .bass_osc
                .next_sample(Waveform::Triangle, self.bass_hz, sr)
                * self.bass_env
                * atk
                * motif.bass_gain;
            out_l += s * self.center_pan.0;
            out_r += s * self.center_pan.1;
        }

        // 4. NES percussion (Kick strictly centered; Hat/Snare slight right).
        if self.perc_age < self.perc_dur {
            let t = self.perc_age / self.perc_dur;
            let env = (1.0 - t) * (1.0 - t);
            self.perc_age += dt;
            match self.perc_kind {
                PercHit::Hat => {
                    let s = self.perc_noise.next_sample(11000.0, sr, false)
                        * 0.65
                        * env
                        * motif.perc_gain;
                    out_l += s * self.perc_pan.0;
                    out_r += s * self.perc_pan.1;
                }
                PercHit::Snare => {
                    let n = self.perc_noise.next_sample(4600.0 - 2200.0 * t, sr, false);
                    let body = self
                        .perc_tri
                        .next_sample(Waveform::Triangle, 195.0 - 95.0 * t, sr);
                    let s = (n * 0.78 + body * 0.35) * env * motif.perc_gain;
                    out_l += s * self.perc_pan.0;
                    out_r += s * self.perc_pan.1;
                }
                PercHit::Kick => {
                    let f = self.kick_hz;
                    self.kick_hz *= self.kick_mul;
                    let s = self.perc_tri.next_sample(Waveform::Triangle, f, sr)
                        * 1.25
                        * env
                        * motif.perc_gain;
                    out_l += s * self.center_pan.0;
                    out_r += s * self.center_pan.1;
                }
                PercHit::None => {}
            }
        }

        // 5. Crisp combat-entry stinger (D5 + A5 power fifth stab on beat swap).
        if self.stinger_env > 0.002 {
            self.stinger_age += dt;
            self.stinger_env *= self.stinger_decay_mul;
            let atk = (self.stinger_age * 500.0).min(1.0);
            let a = self
                .stinger_osc_a
                .next_sample(Waveform::Pulse(DutyCycle::D25), midi_to_hz(74.0), sr);
            let b = self
                .stinger_osc_b
                .next_sample(Waveform::Pulse(DutyCycle::D12_5), midi_to_hz(81.0), sr);
            let s = (a * 0.6 + b * 0.4) * self.stinger_env * atk * 0.16;
            out_l += s * self.center_pan.0;
            out_r += s * self.center_pan.1;
        }

        (out_l * self.master_env, out_r * self.master_env)
    }
}
