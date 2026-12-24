//! Procedural 8-bit dark-fantasy "Midnight Crypt" BGM sequencer.
//!
//! 4 NES APU-style channels:
//! - Pulse 1: Lead melody (25%/50% duty with subtle vibrato)
//! - Pulse 2: Crypt arpeggio / counter-harmony (12.5%/25% duty)
//! - Triangle: 4-bit quantized walking crypt bassline
//! - Noise: Light LFSR hi-hat / snare / tick percussion
//!
//! Three motifs dynamically selected by room state:
//! - `CryptCalm`: Hub & Puzzle rooms (moody minor crypt motif)
//! - `Combat`: Driving action motif for combat rooms
//! - `Boss`: Urgent dramatic motif for The Reliquary Lich

use std::f32::consts::TAU;

use crate::osc::{midi_to_hz, DutyCycle, LfsrNoise, NesOsc, Waveform};

const STEPS_PER_PATTERN: usize = 64; // 4 bars of 16th notes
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
    bpm: f32,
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
    // Bar 1
    50, REST, REST, REST, 50, REST, 53, REST, 57, REST, REST, REST, 53, REST, 52, REST,
    // Bar 2
    46, REST, REST, REST, 50, REST, 48, REST, 45, REST, REST, REST, 49, REST, 45, REST,
    // Bar 3
    43, REST, REST, REST, 46, REST, 48, REST, 50, REST, REST, REST, 53, REST, 50, REST,
    // Bar 4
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
    // Bar 1 (Dm): punchy baroque-NES hook
    74, REST, 74, 77, 81, REST, 79, 77, 76, REST, 74, REST, 69, REST, 72, REST,
    // Bar 2 (Bb -> C): heroic lift
    70, REST, 70, 74, 77, REST, 76, 74, 72, REST, 76, REST, 79, REST, 76, REST,
    // Bar 3 (Dm -> Gm): syncopated sprint
    81, REST, 81, 82, 81, REST, 79, 77, 74, REST, 77, 79, 77, REST, 74, 70,
    // Bar 4 (A7 -> Dm): fierce harmonic-minor turn
    73, REST, 76, REST, 81, REST, 79, 76, 74, REST, REST, 73, 74, REST, REST, REST,
];

const COMBAT_ARP: [i8; STEPS_PER_PATTERN] = [
    // Bar 1 (Dm)
    62, 65, 69, 65, 62, 65, 69, 74, 62, 65, 69, 65, 62, 65, 69, 65,
    // Bar 2 (Bb -> C)
    58, 62, 65, 62, 58, 62, 65, 70, 60, 64, 67, 64, 60, 64, 67, 72,
    // Bar 3 (Dm -> Gm)
    62, 65, 69, 74, 62, 65, 69, 65, 55, 58, 62, 67, 55, 58, 62, 58,
    // Bar 4 (A7 -> Dm)
    57, 61, 64, 69, 57, 61, 64, 67, 62, 65, 69, 74, 69, 65, 62, REST,
];

const COMBAT_BASS: [i8; STEPS_PER_PATTERN] = [
    // Bar 1: pumping octaves
    50, REST, 62, REST, 50, REST, 62, REST, 50, REST, 57, REST, 53, REST, 50, REST,
    // Bar 2
    46, REST, 58, REST, 46, REST, 58, REST, 48, REST, 60, REST, 48, REST, 55, REST,
    // Bar 3
    50, REST, 62, REST, 53, REST, 57, REST, 43, REST, 55, REST, 46, REST, 50, REST,
    // Bar 4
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
    // Bar 1 (Dm): relentless urgent staccato climbing menace
    74, 77, 81, REST, 82, 81, 77, 74, 81, REST, 85, REST, 86, REST, 85, 81,
    // Bar 2 (G#dim7 -> A7): sinister tritone tension
    80, REST, 77, 80, 83, REST, 80, 77, 76, REST, 73, 76, 81, REST, 79, 76,
    // Bar 3 (Gm -> Bb -> A): dramatic cascade
    82, 81, 79, 77, 79, 77, 74, 70, 74, 77, 81, 82, 81, REST, 79, 77,
    // Bar 4 (A7 -> Dm): blazing boss climax trill
    76, 77, 76, 73, 76, 81, 85, 81, 86, REST, 85, 86, 81, REST, REST, REST,
];

const BOSS_ARP: [i8; STEPS_PER_PATTERN] = [
    // Bar 1 (Dm rapid ostinato)
    62, 69, 65, 69, 62, 69, 74, 69, 62, 69, 65, 69, 61, 69, 64, 69,
    // Bar 2 (G#dim7 -> A7)
    56, 62, 59, 65, 56, 62, 68, 62, 57, 61, 64, 69, 57, 61, 67, 64,
    // Bar 3 (Gm -> Bb)
    55, 58, 62, 67, 55, 58, 62, 58, 58, 62, 65, 70, 57, 61, 64, 69,
    // Bar 4 (A7 -> Dm)
    57, 64, 61, 64, 57, 64, 69, 64, 62, 65, 69, 74, 69, 65, 62, 69,
];

const BOSS_BASS: [i8; STEPS_PER_PATTERN] = [
    // Bar 1: galloping boss bassline
    50, 50, 62, 50, 50, 50, 62, 53, 50, 50, 57, 50, 49, 49, 61, 49,
    // Bar 2
    44, 44, 56, 44, 47, 47, 59, 47, 45, 45, 57, 45, 45, 48, 49, 52,
    // Bar 3
    43, 43, 55, 43, 46, 46, 58, 46, 46, 46, 58, 46, 45, 45, 57, 45,
    // Bar 4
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
            lead_gain: 0.12,
            arp_gain: 0.065,
            bass_gain: 0.17,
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
            lead_gain: 0.135,
            arp_gain: 0.075,
            bass_gain: 0.19,
            perc_gain: 0.085,
            lead: &COMBAT_LEAD,
            arp: &COMBAT_ARP,
            bass: &COMBAT_BASS,
            perc: &COMBAT_PERC,
        },
        BgmMode::Boss => Motif {
            bpm: 172.0,
            lead_duty: DutyCycle::D25,
            arp_duty: DutyCycle::D12_5,
            lead_gain: 0.145,
            arp_gain: 0.085,
            bass_gain: 0.21,
            perc_gain: 0.095,
            lead: &BOSS_LEAD,
            arp: &BOSS_ARP,
            bass: &BOSS_BASS,
            perc: &BOSS_PERC,
        },
    }
}

/// Toggleable procedural 8-bit Midnight Crypt BGM sequencer.
pub struct BgmSequencer {
    enabled: bool,
    mode: BgmMode,
    pending_mode: Option<BgmMode>,
    master_env: f32,
    transition_env: f32,

    step_index: usize,
    step_elapsed: f32,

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

    // Precomputed per-sample decay multipliers (avoids exp()/powf() per sample!)
    cached_sr: f32,
    cached_mode: BgmMode,
    lead_decay_mul: f32,
    arp_decay_mul: f32,
    bass_decay_mul: f32,
}

impl Default for BgmSequencer {
    fn default() -> Self {
        Self::new()
    }
}

impl BgmSequencer {
    pub fn new() -> Self {
        let mut seq = Self {
            enabled: true,
            mode: BgmMode::CryptCalm,
            pending_mode: None,
            master_env: 1.0,
            transition_env: 1.0,
            step_index: 0,
            step_elapsed: 0.0,
            lead_osc: NesOsc::new(0x1111),
            lead_hz: 0.0,
            lead_env: 0.0,
            lead_age: 0.0,
            arp_osc: NesOsc::new(0x2222),
            arp_hz: 0.0,
            arp_env: 0.0,
            arp_age: 0.0,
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
            cached_sr: 0.0,
            cached_mode: BgmMode::CryptCalm,
            lead_decay_mul: 1.0,
            arp_decay_mul: 1.0,
            bass_decay_mul: 1.0,
        };
        seq.trigger_step(0);
        seq
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub fn set_mode(&mut self, mode: BgmMode) {
        if self.mode == mode && self.pending_mode.is_none() {
            return;
        }
        if self.pending_mode == Some(mode) {
            return;
        }
        self.pending_mode = Some(mode);
    }

    fn trigger_step(&mut self, step: usize) {
        let motif = motif_for(self.mode);
        let idx = step % STEPS_PER_PATTERN;

        let lead_note = motif.lead[idx];
        if lead_note >= 0 {
            self.lead_hz = midi_to_hz(lead_note as f32);
            self.lead_env = 1.0;
            self.lead_age = 0.0;
        }

        let arp_note = motif.arp[idx];
        if arp_note >= 0 {
            self.arp_hz = midi_to_hz(arp_note as f32);
            self.arp_env = 1.0;
            self.arp_age = 0.0;
        }

        let bass_note = motif.bass[idx];
        if bass_note >= 0 {
            self.bass_hz = midi_to_hz(bass_note as f32);
            self.bass_env = 1.0;
            self.bass_age = 0.0;
        }

        let perc = motif.perc[idx];
        if perc != PercHit::None {
            self.perc_kind = perc;
            self.perc_age = 0.0;
            self.perc_dur = match perc {
                PercHit::Hat => 0.032,
                PercHit::Snare => 0.085,
                PercHit::Kick => 0.075,
                PercHit::None => 0.01,
            };
            if perc == PercHit::Kick {
                self.kick_hz = 148.0;
                if self.cached_sr > 0.0 {
                    self.kick_mul = (38.0_f32 / 148.0).powf(1.0 / (self.perc_dur * self.cached_sr));
                }
            }
        }
    }

    #[inline]
    fn ensure_decay_cache(&mut self, sample_rate: f32) {
        if (self.cached_sr - sample_rate).abs() < 1.0 && self.cached_mode == self.mode {
            return;
        }
        self.cached_sr = sample_rate;
        self.cached_mode = self.mode;
        let dt = 1.0 / sample_rate;
        let (lead_decay, arp_decay, bass_decay) = match self.mode {
            BgmMode::CryptCalm => (3.0_f32, 7.5_f32, 2.8_f32),
            BgmMode::Combat => (4.8_f32, 11.5_f32, 5.5_f32),
            BgmMode::Boss => (6.0_f32, 13.5_f32, 6.8_f32),
        };
        self.lead_decay_mul = (-lead_decay * dt).exp();
        self.arp_decay_mul = (-arp_decay * dt).exp();
        self.bass_decay_mul = (-bass_decay * dt).exp();
        self.kick_mul = (38.0_f32 / 148.0).powf(dt / 0.075);
    }

    /// Render a single mono BGM sample.
    #[inline]
    pub fn next_sample(&mut self, sample_rate: f32) -> f32 {
        let dt = 1.0 / sample_rate;

        // Smooth enable/disable ramp (~30ms) so toggling BGM never clicks.
        let target_master = if self.enabled { 1.0 } else { 0.0 };
        self.master_env += (target_master - self.master_env) * (35.0 * dt).min(1.0);
        if self.master_env < 0.0005 && !self.enabled {
            self.master_env = 0.0;
            return 0.0;
        }

        // Smooth fade-out/swap/fade-in when switching between Hub, Combat, and Boss motifs.
        if let Some(next_mode) = self.pending_mode {
            self.transition_env -= 16.0 * dt;
            if self.transition_env <= 0.0 {
                self.transition_env = 0.0;
                self.mode = next_mode;
                self.pending_mode = None;
                self.step_index = 0;
                self.step_elapsed = 0.0;
                self.lead_env = 0.0;
                self.arp_env = 0.0;
                self.bass_env = 0.0;
                self.trigger_step(0);
            }
        } else if self.transition_env < 1.0 {
            self.transition_env = (self.transition_env + 18.0 * dt).min(1.0);
        }

        self.ensure_decay_cache(sample_rate);
        let motif = motif_for(self.mode);
        let step_secs = 60.0 / (motif.bpm * 4.0); // 16th note duration

        self.step_elapsed += dt;
        if self.step_elapsed >= step_secs {
            self.step_elapsed -= step_secs;
            self.step_index = (self.step_index + 1) % STEPS_PER_PATTERN;
            self.trigger_step(self.step_index);
        }

        // 1. Lead pulse voice (with delayed subtle NES vibrato + 2ms de-click attack).
        self.lead_age += dt;
        self.lead_env *= self.lead_decay_mul;
        let lead_sample = if self.lead_hz > 0.0 && self.lead_env > 0.004 {
            let atk = (self.lead_age * 500.0).min(1.0);
            let vib_amt = ((self.lead_age - 0.12).max(0.0) * 6.0).min(1.0);
            let vib = (self.lead_age * 6.2 * TAU).sin() * 0.008 * vib_amt;
            let hz = self.lead_hz * (1.0 + vib);
            self.lead_osc
                .next_sample(Waveform::Pulse(motif.lead_duty), hz, sample_rate)
                * self.lead_env
                * atk
                * motif.lead_gain
        } else {
            0.0
        };

        // 2. Arpeggio pulse voice (staccato crypt harpsichord feel + 2ms de-click attack).
        self.arp_age += dt;
        self.arp_env *= self.arp_decay_mul;
        let arp_sample = if self.arp_hz > 0.0 && self.arp_env > 0.004 {
            let atk = (self.arp_age * 500.0).min(1.0);
            self.arp_osc
                .next_sample(Waveform::Pulse(motif.arp_duty), self.arp_hz, sample_rate)
                * self.arp_env
                * atk
                * motif.arp_gain
        } else {
            0.0
        };

        // 3. 4-bit Triangle walking crypt bassline (+ 2ms de-click attack).
        self.bass_age += dt;
        self.bass_env *= self.bass_decay_mul;
        let bass_sample = if self.bass_hz > 0.0 && self.bass_env > 0.005 {
            let atk = (self.bass_age * 500.0).min(1.0);
            self.bass_osc
                .next_sample(Waveform::Triangle, self.bass_hz, sample_rate)
                * self.bass_env
                * atk
                * motif.bass_gain
        } else {
            0.0
        };

        // 4. Light NES percussion (hi-hat / snare / kick).
        let perc_sample = if self.perc_age < self.perc_dur {
            let t = self.perc_age / self.perc_dur;
            let env = (1.0 - t) * (1.0 - t);
            self.perc_age += dt;
            let raw = match self.perc_kind {
                PercHit::Hat => self.perc_noise.next_sample(11000.0, sample_rate, false) * 0.65,
                PercHit::Snare => {
                    let n = self
                        .perc_noise
                        .next_sample(4600.0 - 2200.0 * t, sample_rate, false);
                    let body = self
                        .perc_tri
                        .next_sample(Waveform::Triangle, 195.0 - 95.0 * t, sample_rate);
                    n * 0.78 + body * 0.35
                }
                PercHit::Kick => {
                    let f = self.kick_hz;
                    self.kick_hz *= self.kick_mul;
                    self.perc_tri
                        .next_sample(Waveform::Triangle, f, sample_rate)
                        * 1.25
                }
                PercHit::None => 0.0,
            };
            raw * env * motif.perc_gain
        } else {
            0.0
        };

        (lead_sample + arp_sample + bass_sample + perc_sample) * self.master_env * self.transition_env
    }
}
