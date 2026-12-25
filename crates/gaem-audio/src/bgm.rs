//! Zero-allocation seeded procedural multi-biome stereo 8-bit BGM composer for GAEM.
//!
//! 4 NES APU-style channels with narrow phone-friendly stereo placement (bass/kick centered):
//! - Pulse 1: PolyBLEP lead melody (biome motifs developed across Intro/A/A'/B/Breakdown/C/A'')
//! - Pulse 2: PolyBLEP arpeggio + call-and-response counter-melody (intensity-layered density)
//! - Triangle: 4-bit quantized walking/driving bassline (centered)
//! - Noise + Tri: LFSR hi-hat / snare / kick percussion with 4th-bar drum fills (kick centered)
//!
//! 6 distinct biome tonalities (matching `BiomeKind::index()` `0..=5`):
//! - `0 = HighlandRuins` ("Sunlit Meadow"): G Major / D Dorian (112 BPM calm / 148 BPM combat)
//! - `1 = AutumnSanctuary` ("Autumn Glade"): F Lydian / G Mixolydian (110 BPM calm / 150 BPM combat)
//! - `2 = DesertOasis` ("Sunlit Oasis"): E Hijaz Kar caravan groove (116 BPM calm / 152 BPM combat)
//! - `3 = FrostTundra` ("Glacial Tundra"): A Aeolian / crystalline winter chimes (106 BPM calm / 144 BPM combat)
//! - `4 = MidnightCrypt` ("Midnight Crypt"): D Harmonic Minor gothic harpsichord (104 BPM calm / 146 BPM combat)
//! - `5 = ObsidianCitadel` ("Obsidian Citadel"): E Phrygian Dominant volcanic pulse (110 BPM calm / 156 BPM combat)
//!
//! Musical transitions driven by an exact integer `u64` Q16.16 sample clock (44.1kHz & 48kHz exact):
//! - `CryptCalm -> Combat`: beat-quantized (next quarter-note beat) + crisp combat stinger
//! - `Combat -> CryptCalm`: ~3.5s hysteresis + bar-quantized on outgoing Combat grid
//! - `Any -> Boss` / `Boss -> Any`: bar-quantized on outgoing grid (+ boss modal tension & stinger)

use std::f32::consts::TAU;

use crate::osc::{
    constant_power_pan, flush_denormal, midi_to_hz, DutyCycle, LfsrNoise, NesOsc, Waveform,
};

pub const STEPS_PER_PATTERN: usize = 64; // 4 bars of 16th notes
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SectionKind {
    Intro,
    A,
    APrime,
    B,
    Breakdown,
    C,
    ADoublePrime,
}

struct BiomeSpec {
    /// Tonic MIDI note in octave 4 (60..=71).
    root_midi: i8,
    /// 7-note modal scale intervals in semitones above `root_midi`.
    scale: [i8; 7],
    /// Boss modal tension scale (harmonic minor / Phrygian dominant flavor).
    boss_scale: [i8; 7],
    calm_bpm: f64,
    combat_bpm: f64,
    boss_bpm: f64,
    calm_lead_duty: DutyCycle,
    calm_arp_duty: DutyCycle,
    combat_lead_duty: DutyCycle,
    combat_arp_duty: DutyCycle,
    /// 4 curated 4-bar chord progressions (0-indexed scale degrees `0..7`).
    calm_progs: [[u8; 4]; 4],
    combat_progs: [[u8; 4]; 4],
    boss_progs: [[u8; 4]; 4],
    /// Signature 8-slot rhythmic motif offsets (`i8::MIN` = rest, otherwise scale degree offset).
    motif_a: [i8; 8],
    motif_b: [i8; 8],
}

pub const BIOME_COUNT: usize = 6;
const M_REST: i8 = i8::MIN;

const BIOME_SPECS: [BiomeSpec; BIOME_COUNT] = [
    // 0: HighlandRuins ("Sunlit Meadow") — G Major / D Dorian sunlit open-air highland adventure
    BiomeSpec {
        root_midi: 67, // G4
        scale: [0, 2, 4, 5, 7, 9, 11], // G A B C D E F#
        boss_scale: [0, 2, 3, 6, 7, 8, 11], // Dramatic G harmonic/Hungarian boss tension
        calm_bpm: 112.0,
        combat_bpm: 148.0,
        boss_bpm: 170.0,
        calm_lead_duty: DutyCycle::D50,
        calm_arp_duty: DutyCycle::D25,
        combat_lead_duty: DutyCycle::D25,
        combat_arp_duty: DutyCycle::D12_5,
        calm_progs: [
            [0, 4, 5, 3], // I - V - vi - IV (cheerful sunlit meadow!)
            [0, 3, 4, 0], // I - IV - V - I
            [5, 3, 0, 4], // vi - IV - I - V
            [0, 2, 3, 4], // I - iii - IV - V
        ],
        combat_progs: [
            [0, 4, 5, 4],
            [0, 3, 5, 4],
            [5, 3, 4, 0],
            [0, 5, 3, 4],
        ],
        boss_progs: [
            [0, 5, 6, 4],
            [0, 3, 5, 4],
            [0, 5, 3, 6],
            [0, 6, 5, 4],
        ],
        // Joyful leaping fifth & bright sunlit melody
        motif_a: [0, M_REST, 4, 5, 4, M_REST, 2, 0],
        motif_b: [4, 5, 7, M_REST, 5, 4, 2, M_REST],
    },
    // 1: AutumnSanctuary ("Autumn Glade") — F Lydian / G Mixolydian warm sunlit golden adventure
    BiomeSpec {
        root_midi: 65, // F4
        scale: [0, 2, 4, 6, 7, 9, 11], // F G A B C D E
        boss_scale: [0, 1, 4, 5, 7, 8, 10], // F Phrygian Dominant dramatic boss shift
        calm_bpm: 110.0,
        combat_bpm: 150.0,
        boss_bpm: 174.0,
        calm_lead_duty: DutyCycle::D50,
        calm_arp_duty: DutyCycle::D25,
        combat_lead_duty: DutyCycle::D25,
        combat_arp_duty: DutyCycle::D12_5,
        calm_progs: [
            [0, 1, 2, 1], // I - II - iii - II (classic golden Lydian!)
            [0, 4, 5, 1], // I - V - vi - II
            [5, 4, 1, 0], // vi - V - II - I
            [1, 0, 4, 1], // G Mixolydian II - I - V - II
        ],
        combat_progs: [
            [0, 1, 4, 1],
            [0, 5, 1, 4],
            [1, 4, 5, 0],
            [0, 2, 1, 4],
        ],
        boss_progs: [
            [0, 1, 6, 4],
            [0, 5, 1, 0],
            [3, 1, 6, 4],
            [0, 1, 5, 4],
        ],
        // Buoyant sunlit Lydian #4 lift
        motif_a: [0, 2, 4, M_REST, 3, 4, 2, M_REST],
        motif_b: [4, M_REST, 6, 7, 4, 3, 2, 0],
    },
    // 2: DesertOasis ("Sunlit Oasis") — E Hijaz Kar sunlit caravan groove with darbuka syncopation
    BiomeSpec {
        root_midi: 64, // E4
        scale: [0, 1, 4, 5, 7, 8, 11], // E F G# A B C D# (sparkling Hijaz Kar / double harmonic)
        boss_scale: [0, 1, 4, 6, 7, 8, 11], // Intense desert storm tension
        calm_bpm: 116.0,
        combat_bpm: 152.0,
        boss_bpm: 176.0,
        calm_lead_duty: DutyCycle::D25,
        calm_arp_duty: DutyCycle::D12_5,
        combat_lead_duty: DutyCycle::D25,
        combat_arp_duty: DutyCycle::D12_5,
        calm_progs: [
            [0, 1, 0, 6], // I - bII - I - vii (sunlit caravan sway)
            [0, 1, 3, 0], // I - bII - iv - I
            [0, 5, 1, 0], // I - bVI - bII - I
            [3, 1, 0, 6], // iv - bII - I - vii
        ],
        combat_progs: [
            [0, 1, 4, 1],
            [0, 5, 1, 6],
            [0, 3, 1, 0],
            [0, 1, 5, 6],
        ],
        boss_progs: [
            [0, 1, 6, 1],
            [0, 5, 1, 6],
            [3, 1, 6, 0],
            [0, 1, 3, 6],
        ],
        // Exotic augmented-2nd desert caravan hook (F -> G# -> A -> B)
        motif_a: [0, 1, 2, 3, 2, 1, 0, M_REST],
        motif_b: [4, 5, 6, M_REST, 5, 4, 2, 1],
    },
    // 3: FrostTundra ("Glacial Tundra") — A Aeolian / C Lydian crystalline high-chime alpine adventure
    BiomeSpec {
        root_midi: 69, // A4
        scale: [0, 2, 3, 5, 7, 8, 10], // A B C D E F G
        boss_scale: [0, 2, 3, 6, 7, 8, 11], // Glacial frost-lich tension
        calm_bpm: 106.0,
        combat_bpm: 144.0,
        boss_bpm: 168.0,
        calm_lead_duty: DutyCycle::D12_5, // crystalline bell chime timbre
        calm_arp_duty: DutyCycle::D50,
        combat_lead_duty: DutyCycle::D12_5,
        combat_arp_duty: DutyCycle::D25,
        calm_progs: [
            [0, 2, 5, 6], // i - III(C) - VI(F) - VII(G) (shimmering alpine expanse)
            [2, 5, 6, 0], // III - VI - VII - i
            [0, 3, 2, 6], // i - iv - III - VII
            [5, 6, 2, 0], // VI - VII - III - i
        ],
        combat_progs: [
            [0, 5, 6, 2],
            [0, 3, 5, 6],
            [0, 6, 5, 4],
            [2, 6, 5, 0],
        ],
        boss_progs: [
            [0, 5, 6, 4],
            [0, 3, 6, 4],
            [5, 3, 6, 4],
            [0, 6, 5, 4],
        ],
        // Shimmering crystalline falling/rising icicle chime motif
        motif_a: [0, M_REST, 4, M_REST, 7, 6, 4, 2],
        motif_b: [2, 4, 6, M_REST, 4, 2, 0, M_REST],
    },
    // 4: MidnightCrypt ("Midnight Crypt") — D Harmonic Minor (D E F G A Bb C#), gothic harpsichord-NES
    BiomeSpec {
        root_midi: 62, // D4
        scale: [0, 2, 3, 5, 7, 8, 11],
        boss_scale: [0, 1, 3, 6, 7, 8, 11], // Gothic dim7/harmonic tension
        calm_bpm: 104.0,
        combat_bpm: 146.0,
        boss_bpm: 172.0,
        calm_lead_duty: DutyCycle::D50,
        calm_arp_duty: DutyCycle::D12_5,
        combat_lead_duty: DutyCycle::D25,
        combat_arp_duty: DutyCycle::D12_5,
        calm_progs: [
            [0, 5, 3, 4], // i - VI - iv - V
            [0, 5, 6, 0], // i - VI - vii° - i
            [3, 0, 5, 4], // iv - i - VI - V
            [0, 4, 5, 4], // i - V - VI - V
        ],
        combat_progs: [
            [0, 5, 6, 4],
            [0, 3, 5, 4],
            [0, 5, 3, 6],
            [3, 5, 4, 0],
        ],
        boss_progs: [
            [0, 6, 5, 4],
            [0, 3, 6, 4],
            [5, 6, 4, 0],
            [0, 5, 6, 4],
        ],
        // Baroque descending sigh & leading-tone turn
        motif_a: [0, M_REST, 2, 1, 0, M_REST, -1, 0],
        motif_b: [4, 5, 4, 2, 1, M_REST, -1, 0],
    },
    // 5: ObsidianCitadel ("Obsidian Citadel") — E Phrygian Dominant (E F G# A B C D), volcanic pulse
    BiomeSpec {
        root_midi: 64, // E4
        scale: [0, 1, 4, 5, 7, 8, 10],
        boss_scale: [0, 1, 4, 6, 7, 8, 10], // Heavy volcanic boss tension
        calm_bpm: 110.0,
        combat_bpm: 156.0,
        boss_bpm: 178.0,
        calm_lead_duty: DutyCycle::D25,
        calm_arp_duty: DutyCycle::D12_5,
        combat_lead_duty: DutyCycle::D12_5,
        combat_arp_duty: DutyCycle::D25,
        calm_progs: [
            [0, 1, 6, 0], // I - bII - bvii - I
            [0, 1, 3, 1], // I - bII - iv - bII
            [0, 5, 6, 1], // I - bVI - bvii - bII
            [3, 1, 6, 0], // iv - bII - bvii - I
        ],
        combat_progs: [
            [0, 1, 6, 1],
            [0, 1, 5, 1],
            [0, 3, 1, 6],
            [0, 1, 3, 6],
        ],
        boss_progs: [
            [0, 1, 6, 1],
            [0, 5, 1, 6],
            [1, 0, 5, 6],
            [0, 1, 3, 1],
        ],
        // Heavy volcanic rhythmic riff
        motif_a: [0, 1, 2, M_REST, 1, 0, -1, M_REST],
        motif_b: [4, 5, 4, 2, 1, 2, 1, 0],
    },
];

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline]
fn seed_rng(biome: u8, seed: u32, mode: BgmMode, salt: u64) -> u64 {
    let mode_bits = match mode {
        BgmMode::CryptCalm => 0x11u64,
        BgmMode::Combat => 0x22u64,
        BgmMode::Boss => 0x33u64,
    };
    let mut s = ((biome as u64 + 1) << 56)
        ^ ((seed as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ (mode_bits << 40)
        ^ salt.wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ 0xD1B5_4A32_D192_ED03;
    // Mix thoroughly
    let _ = xorshift64(&mut s);
    let _ = xorshift64(&mut s);
    s
}

/// Convert a signed scale degree relative to `root_midi` into a clamped MIDI note.
#[inline]
fn degree_to_midi(root_midi: i8, scale: &[i8; 7], degree: i32, octave_shift: i32) -> i8 {
    let oct = degree.div_euclid(7) + octave_shift;
    let deg_idx = degree.rem_euclid(7) as usize;
    let midi = (root_midi as i32) + oct * 12 + (scale[deg_idx] as i32);
    midi.clamp(33, 95) as i8
}

/// Zero-allocation seeded procedural stereo 8-bit multi-biome BGM sequencer.
pub struct BgmSequencer {
    sample_rate: f32,
    enabled: bool,
    biome: u8,
    biome_seed: u32,
    mode: BgmMode,
    desired_mode: BgmMode,
    pending_mode: Option<BgmMode>,
    /// Number of samples remaining in the ~3.5s Combat -> Calm hysteresis countdown.
    calm_hysteresis_remaining: u64,
    intensity: u8,
    master_env: f32,

    // Procedural multi-section composer state (strictly fixed-size, zero heap allocs).
    section: SectionKind,
    section_counter: u32,
    rng_state: u64,
    lead_pat: [i8; STEPS_PER_PATTERN],
    arp_pat: [i8; STEPS_PER_PATTERN],
    bass_pat: [i8; STEPS_PER_PATTERN],
    perc_pat: [PercHit; STEPS_PER_PATTERN],

    // Exact rational integer step clock: `step_accum += step_num` per sample, wraps at `step_denom`
    // (0 rounding error forever across 44.1kHz, 48kHz, 96kHz, and every integer BPM).
    sample_clock: u64,
    step_accum: u64,
    step_num: u64,
    step_denom: u64,
    step_index: usize,

    // Crisp combat/boss-entry stinger voice.
    stinger_osc_a: NesOsc,
    stinger_osc_b: NesOsc,
    stinger_hz_a: f32,
    stinger_hz_b: f32,
    stinger_env: f32,
    stinger_age: f32,

    // Lead channel
    lead_osc: NesOsc,
    lead_hz: f32,
    lead_env: f32,
    lead_age: f32,

    // Arpeggio / call-and-response harmony channel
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
        let default_biome = 0u8; // HighlandRuins (outdoor Moonlit Camp default)
        let default_seed = 0x5EED_0001u32;
        let mut seq = Self {
            sample_rate: sr,
            enabled: true,
            biome: default_biome,
            biome_seed: default_seed,
            mode: BgmMode::CryptCalm,
            desired_mode: BgmMode::CryptCalm,
            pending_mode: None,
            calm_hysteresis_remaining: 0,
            intensity: 0,
            master_env: 1.0,
            section: SectionKind::A,
            section_counter: 0,
            rng_state: seed_rng(default_biome, default_seed, BgmMode::CryptCalm, 0),
            lead_pat: [REST; STEPS_PER_PATTERN],
            arp_pat: [REST; STEPS_PER_PATTERN],
            bass_pat: [REST; STEPS_PER_PATTERN],
            perc_pat: [PercHit::None; STEPS_PER_PATTERN],
            sample_clock: 0,
            step_accum: 0,
            step_num: 432,
            step_denom: 2_646_000,
            step_index: 0,
            stinger_osc_a: NesOsc::new(0x7111),
            stinger_osc_b: NesOsc::new(0x7222),
            stinger_hz_a: midi_to_hz(74.0),
            stinger_hz_b: midi_to_hz(81.0),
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
        seq.compose_current_section();
        seq.trigger_step(0);
        seq
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(8000.0);
        if (sr - self.sample_rate).abs() < 0.5 {
            return;
        }
        let prev_frac = if self.step_denom > 0 {
            (self.step_accum as f64) / (self.step_denom as f64)
        } else {
            0.0
        };
        let prev_hyst_secs = self.calm_hysteresis_remaining as f64 / self.sample_rate as f64;
        self.sample_rate = sr;
        self.recompute_rates();
        self.step_accum = (prev_frac.clamp(0.0, 0.9999) * self.step_denom as f64) as u64;
        self.calm_hysteresis_remaining = (prev_hyst_secs * sr as f64).round() as u64;
    }

    /// Select active biome (`0..=5`, matching `BiomeKind::index()`) and deterministic composer seed.
    /// Zero heap allocations.
    pub fn set_biome(&mut self, biome: u8, seed: u32) {
        let clamped = biome % (BIOME_COUNT as u8);
        if self.biome == clamped && self.biome_seed == seed {
            return;
        }
        self.biome = clamped;
        self.biome_seed = seed;
        self.section = if self.mode == BgmMode::CryptCalm {
            SectionKind::Intro
        } else {
            SectionKind::A
        };
        self.section_counter = 0;
        self.rng_state = seed_rng(clamped, seed, self.mode, 0);
        self.recompute_rates();
        self.compose_current_section();
    }

    pub fn current_biome(&self) -> u8 {
        self.biome
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub fn current_mode(&self) -> BgmMode {
        self.mode
    }

    pub fn pending_mode(&self) -> Option<BgmMode> {
        self.pending_mode
    }

    pub fn step_index(&self) -> usize {
        self.step_index
    }

    pub fn sample_clock(&self) -> u64 {
        self.sample_clock
    }

    pub fn current_lead_pattern(&self) -> &[i8; STEPS_PER_PATTERN] {
        &self.lead_pat
    }

    pub fn current_bass_pattern(&self) -> &[i8; STEPS_PER_PATTERN] {
        &self.bass_pat
    }

    pub fn current_section_counter(&self) -> u32 {
        self.section_counter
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
            // Re-entering current mode clears any stale pending transition or calm countdown.
            self.pending_mode = None;
            self.calm_hysteresis_remaining = 0;
            return;
        }

        match (self.mode, next) {
            (BgmMode::Combat, BgmMode::CryptCalm) => {
                // Clear any stale pending mode (e.g. an aborted Boss transition) cleanly!
                if self.pending_mode != Some(BgmMode::CryptCalm) {
                    self.pending_mode = None;
                }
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

    #[inline]
    fn biome_spec(&self) -> &'static BiomeSpec {
        &BIOME_SPECS[(self.biome as usize) % BIOME_SPECS.len()]
    }

    #[inline]
    fn current_bpm(&self) -> f64 {
        let spec = self.biome_spec();
        match self.mode {
            BgmMode::CryptCalm => spec.calm_bpm,
            BgmMode::Combat => spec.combat_bpm,
            BgmMode::Boss => spec.boss_bpm,
        }
    }

    #[inline]
    fn channel_gains(&self) -> (DutyCycle, DutyCycle, f32, f32, f32, f32) {
        let spec = self.biome_spec();
        match self.mode {
            BgmMode::CryptCalm => (
                spec.calm_lead_duty,
                spec.calm_arp_duty,
                0.130,
                0.072,
                0.180,
                0.056,
            ),
            BgmMode::Combat => (
                spec.combat_lead_duty,
                spec.combat_arp_duty,
                0.145,
                0.082,
                0.200,
                0.092,
            ),
            BgmMode::Boss => (
                spec.combat_lead_duty,
                DutyCycle::D12_5,
                0.155,
                0.090,
                0.220,
                0.102,
            ),
        }
    }

    fn recompute_rates(&mut self) {
        let sr = self.sample_rate as f64;
        let prev_frac = if self.step_denom > 0 {
            (self.step_accum as f64) / (self.step_denom as f64)
        } else {
            0.0
        };
        // Exact rational step clock: `bpm * 4` 16th-notes per `60 * sr` samples (scaled ×100 for fractional BPM safety).
        self.step_num = ((self.current_bpm() * 4.0 * 100.0).round() as u64).max(1);
        self.step_denom = ((sr * 60.0 * 100.0).round() as u64).max(self.step_num);
        self.step_accum = (prev_frac.clamp(0.0, 0.999999) * self.step_denom as f64).floor() as u64;

        let dt = 1.0 / self.sample_rate;
        let (lead_decay, arp_decay, bass_decay) = match self.mode {
            BgmMode::CryptCalm => (3.0_f32, 7.2_f32, 2.8_f32),
            BgmMode::Combat => (4.8_f32, 11.2_f32, 5.5_f32),
            BgmMode::Boss => (6.0_f32, 13.5_f32, 6.8_f32),
        };
        self.lead_decay_mul = (-lead_decay * dt).exp();
        self.arp_decay_mul = (-arp_decay * dt).exp();
        self.bass_decay_mul = (-bass_decay * dt).exp();
        self.stinger_decay_mul = (-9.5 * dt).exp();
        self.kick_mul = (38.0_f32 / 148.0).powf(dt / 0.075);
        // Smooth ~8ms clickless ramp when enabling/disabling BGM.
        self.master_ramp_alpha = (1.0 - (-1.0 / (0.008 * self.sample_rate)).exp()).clamp(0.001, 1.0);
    }

    /// Deterministically advance through the weighted multi-section musical form graph:
    /// `Intro -> A -> A' -> B -> Breakdown -> C -> A''`.
    fn advance_section(&mut self) {
        let r = (xorshift64(&mut self.rng_state) % 100) as u32;
        self.section = match self.section {
            SectionKind::Intro => SectionKind::A,
            SectionKind::A => {
                if r < 70 {
                    SectionKind::APrime
                } else {
                    SectionKind::B
                }
            }
            SectionKind::APrime => {
                if r < 72 {
                    SectionKind::B
                } else {
                    SectionKind::Breakdown
                }
            }
            SectionKind::B => {
                if r < 48 {
                    SectionKind::Breakdown
                } else {
                    SectionKind::C
                }
            }
            SectionKind::Breakdown => {
                if r < 68 {
                    SectionKind::C
                } else {
                    SectionKind::A
                }
            }
            SectionKind::C => {
                if r < 74 {
                    SectionKind::ADoublePrime
                } else {
                    SectionKind::A
                }
            }
            SectionKind::ADoublePrime => {
                if r < 58 {
                    SectionKind::B
                } else {
                    SectionKind::Breakdown
                }
            }
        };
        self.section_counter = self.section_counter.wrapping_add(1);
        self.compose_current_section();
    }

    /// Procedurally compose 4 bars (64 16th-note steps) into the fixed-size internal pattern
    /// buffers using only stack/struct storage (ZERO heap allocations).
    fn compose_current_section(&mut self) {
        let spec = self.biome_spec();
        let scale = if self.mode == BgmMode::Boss {
            &spec.boss_scale
        } else {
            &spec.scale
        };
        let root = spec.root_midi;
        let sec = self.section;
        let mode = self.mode;

        let prev_lead = self.lead_pat;

        self.lead_pat.fill(REST);
        self.arp_pat.fill(REST);
        self.bass_pat.fill(REST);
        self.perc_pat.fill(PercHit::None);

        // Select a curated 4-bar chord progression for this mode + section.
        let progs = match mode {
            BgmMode::CryptCalm => &spec.calm_progs,
            BgmMode::Combat => &spec.combat_progs,
            BgmMode::Boss => &spec.boss_progs,
        };
        let prog_idx = match sec {
            SectionKind::Intro | SectionKind::A => (xorshift64(&mut self.rng_state) % 2) as usize,
            SectionKind::APrime => 1 + (xorshift64(&mut self.rng_state) % 2) as usize,
            SectionKind::B | SectionKind::Breakdown => {
                2 + (xorshift64(&mut self.rng_state) % 2) as usize
            }
            SectionKind::C | SectionKind::ADoublePrime => {
                (xorshift64(&mut self.rng_state) as usize) % progs.len()
            }
        };
        let chords = progs[prog_idx % progs.len()];

        // Section-specific melodic register, rhythmic variation, and texture parameters.
        let section_deg_lift: i32 = match sec {
            SectionKind::Intro => 0,
            SectionKind::A => 0,
            SectionKind::APrime => 0,
            SectionKind::B => 2, // contrast up a 3rd
            SectionKind::Breakdown => 0,
            SectionKind::C => 4, // soaring climax up a 5th
            SectionKind::ADoublePrime => 0,
        };
        let syncopate = matches!(
            sec,
            SectionKind::APrime | SectionKind::C | SectionKind::ADoublePrime
        ) || (xorshift64(&mut self.rng_state) & 1) == 1;
        let octave_flourish = matches!(sec, SectionKind::C | SectionKind::ADoublePrime);
        let call_response = matches!(
            sec,
            SectionKind::APrime | SectionKind::B | SectionKind::C | SectionKind::ADoublePrime
        );

        let arp_style = (xorshift64(&mut self.rng_state) % 3) as u8;
        let fill_style = (xorshift64(&mut self.rng_state) % 3) as u8;

        for bar in 0..4usize {
            let chord_deg = chords[bar] as i32;
            let bar_start = bar * STEPS_PER_BAR;

            // Choose motif template with per-bar development & variation.
            let base_motif = if bar % 2 == 0 {
                &spec.motif_a
            } else {
                &spec.motif_b
            };

            // 1. Pulse 1 Lead Melody
            let bar_oct = if octave_flourish && bar >= 2 {
                2
            } else if sec == SectionKind::Intro && bar < 2 {
                2
            } else {
                1
            };

            let lead_muted_bar = (sec == SectionKind::Breakdown && bar < 2)
                || (sec == SectionKind::Intro && bar == 0 && mode == BgmMode::CryptCalm);

            if !lead_muted_bar {
                for slot in 0..8usize {
                    let raw_off = base_motif[slot];
                    if raw_off == M_REST {
                        continue;
                    }
                    // Sparse breathing room in Calm Intro / Breakdown bars.
                    if matches!(sec, SectionKind::Intro | SectionKind::Breakdown)
                        && (slot % 2 == 1)
                        && (xorshift64(&mut self.rng_state) % 3 != 0)
                    {
                        continue;
                    }
                    // Syncopation shifts selected off-beat notes by +1 sixteenth step.
                    let mut step_in_bar = slot * 2;
                    if syncopate && (slot == 3 || slot == 6) && step_in_bar + 1 < STEPS_PER_BAR {
                        step_in_bar += 1;
                    }
                    // Subtle melodic ornament (passing step / neighbor tone / turn on bar 3-4).
                    let r = (xorshift64(&mut self.rng_state) % 10) as i32;
                    let ornament = if bar == 3 && slot >= 6 {
                        // Cadential approach back toward tonic / leading tone
                        if mode == BgmMode::Boss { -1 } else { 0 }
                    } else if r == 0 {
                        1
                    } else if r == 1 {
                        -1
                    } else {
                        0
                    };

                    let deg = chord_deg + (raw_off as i32) + section_deg_lift + ornament;
                    let note = degree_to_midi(root, scale, deg, bar_oct);
                    self.lead_pat[bar_start + step_in_bar] = note;

                    // Combat & Boss add crisp 16th-note double-pick accents on selected beats.
                    if mode != BgmMode::CryptCalm
                        && (slot == 0 || slot == 4)
                        && step_in_bar + 1 < STEPS_PER_BAR
                        && (xorshift64(&mut self.rng_state) % 3 == 0)
                    {
                        let pick_deg = deg + if mode == BgmMode::Boss { 1 } else { 0 };
                        self.lead_pat[bar_start + step_in_bar + 1] =
                            degree_to_midi(root, scale, pick_deg, bar_oct);
                    }
                }
            }

            // 2. Pulse 2 Arpeggio & Call-and-Response Counter-Melody
            let chord_tones: [i32; 4] = [chord_deg, chord_deg + 2, chord_deg + 4, chord_deg + 7];
            let arp_stride = match mode {
                BgmMode::CryptCalm => {
                    if sec == SectionKind::Breakdown {
                        4
                    } else {
                        2
                    }
                }
                BgmMode::Combat | BgmMode::Boss => {
                    if sec == SectionKind::Breakdown {
                        2
                    } else {
                        1
                    }
                }
            };
            for s in (0..STEPS_PER_BAR).step_by(arp_stride) {
                let idx = bar_start + s;
                let tone_i = match arp_style {
                    0 => (s / arp_stride) % 4, // ascending 1-3-5-8
                    1 => [0, 2, 1, 2][(s / arp_stride) % 4], // Alberti/baroque 1-5-3-5
                    _ => [0, 1, 2, 1][(s / arp_stride) % 4], // pendulum 1-3-5-3
                };
                let oct = if mode == BgmMode::Boss && (s % 4 == 2) {
                    1
                } else {
                    0
                };
                self.arp_pat[idx] = degree_to_midi(root, scale, chord_tones[tone_i], oct);
            }

            // Call-and-response counter-melody: when Pulse 1 rests on beats 3-4, Pulse 2 answers!
            if call_response && self.lead_pat[bar_start + 10] == REST && self.lead_pat[bar_start + 12] == REST {
                let answer_oct = if sec == SectionKind::C { 1 } else { 0 };
                self.arp_pat[bar_start + 10] =
                    degree_to_midi(root, scale, chord_deg + 4 + section_deg_lift, answer_oct);
                self.arp_pat[bar_start + 12] =
                    degree_to_midi(root, scale, chord_deg + 2 + section_deg_lift, answer_oct);
                if bar_start + 14 < STEPS_PER_PATTERN {
                    self.arp_pat[bar_start + 14] =
                        degree_to_midi(root, scale, chord_deg + section_deg_lift, answer_oct);
                }
            }

            // 3. Triangle Bassline (walking in Calm, driving octave-pump in Combat/Boss)
            let bass_root = degree_to_midi(root, scale, chord_deg, -1);
            let bass_fifth = degree_to_midi(root, scale, chord_deg + 4, -1);
            let bass_third = degree_to_midi(root, scale, chord_deg + 2, -1);
            let bass_oct = (bass_root + 12).min(68);
            match mode {
                BgmMode::CryptCalm => {
                    self.bass_pat[bar_start] = bass_root;
                    if sec != SectionKind::Intro || bar >= 2 {
                        self.bass_pat[bar_start + 4] = bass_root;
                        self.bass_pat[bar_start + 8] = bass_fifth;
                        if sec != SectionKind::Breakdown {
                            self.bass_pat[bar_start + 12] = bass_third;
                            self.bass_pat[bar_start + 14] =
                                degree_to_midi(root, scale, chord_deg + 1, -1);
                        }
                    }
                }
                BgmMode::Combat => {
                    for s in (0..STEPS_PER_BAR).step_by(2) {
                        self.bass_pat[bar_start + s] = match s {
                            0 | 4 | 8 => bass_root,
                            2 | 6 => bass_oct,
                            10 => bass_fifth,
                            12 => bass_third,
                            _ => bass_root,
                        };
                    }
                }
                BgmMode::Boss => {
                    // Urgent driving 16th-note pedal + octave jumps
                    for s in 0..STEPS_PER_BAR {
                        self.bass_pat[bar_start + s] = match s % 4 {
                            0 | 1 => bass_root,
                            2 => bass_oct,
                            _ => {
                                if s >= 12 {
                                    bass_fifth
                                } else {
                                    bass_root
                                }
                            }
                        };
                    }
                }
            }

            // 4. NES Percussion (strip back on Intro/Breakdown, build 4th-bar drum fills!)
            let is_fill_bar = bar == 3;
            match mode {
                BgmMode::CryptCalm => {
                    if self.biome == 2 && (sec != SectionKind::Intro || bar >= 1) {
                        // DesertOasis: rhythmic darbuka-style caravan groove (dum - tak - dum - tak!)
                        self.perc_pat[bar_start] = PercHit::Kick;
                        self.perc_pat[bar_start + 3] = PercHit::Snare;
                        self.perc_pat[bar_start + 6] = PercHit::Kick;
                        self.perc_pat[bar_start + 8] = PercHit::Hat;
                        if sec != SectionKind::Breakdown {
                            self.perc_pat[bar_start + 10] = PercHit::Snare;
                            self.perc_pat[bar_start + 12] = PercHit::Kick;
                            self.perc_pat[bar_start + 14] = PercHit::Hat;
                        }
                    } else if sec != SectionKind::Intro || bar >= 2 {
                        self.perc_pat[bar_start] = PercHit::Kick;
                        self.perc_pat[bar_start + 4] = PercHit::Hat;
                        self.perc_pat[bar_start + 10] = PercHit::Hat;
                        if sec != SectionKind::Breakdown {
                            self.perc_pat[bar_start + 12] = PercHit::Snare;
                        }
                        if bar == 2 {
                            self.perc_pat[bar_start + 8] = PercHit::Kick;
                        }
                    }
                    if is_fill_bar {
                        self.perc_pat[bar_start + 8] = PercHit::Snare;
                        self.perc_pat[bar_start + 12] = PercHit::Hat;
                        self.perc_pat[bar_start + 14] = PercHit::Snare;
                    }
                }
                BgmMode::Combat => {
                    if sec == SectionKind::Breakdown && bar < 2 {
                        // Half-time breakdown groove before explosion back into C
                        self.perc_pat[bar_start] = PercHit::Kick;
                        self.perc_pat[bar_start + 8] = PercHit::Snare;
                        self.perc_pat[bar_start + 4] = PercHit::Hat;
                        self.perc_pat[bar_start + 12] = PercHit::Hat;
                    } else {
                        self.perc_pat[bar_start] = PercHit::Kick;
                        self.perc_pat[bar_start + 2] = PercHit::Hat;
                        self.perc_pat[bar_start + 4] = PercHit::Snare;
                        self.perc_pat[bar_start + 6] = PercHit::Hat;
                        self.perc_pat[bar_start + 8] = PercHit::Kick;
                        self.perc_pat[bar_start + 10] = if bar % 2 == 0 {
                            PercHit::Kick
                        } else {
                            PercHit::Hat
                        };
                        self.perc_pat[bar_start + 12] = PercHit::Snare;
                        self.perc_pat[bar_start + 14] = PercHit::Hat;
                        if bar % 2 == 1 {
                            self.perc_pat[bar_start + 11] = PercHit::Kick;
                        }
                    }
                    if is_fill_bar {
                        match fill_style {
                            0 => {
                                self.perc_pat[bar_start + 10] = PercHit::Snare;
                                self.perc_pat[bar_start + 12] = PercHit::Snare;
                                self.perc_pat[bar_start + 13] = PercHit::Hat;
                                self.perc_pat[bar_start + 14] = PercHit::Kick;
                                self.perc_pat[bar_start + 15] = PercHit::Snare;
                            }
                            1 => {
                                self.perc_pat[bar_start + 8] = PercHit::Snare;
                                self.perc_pat[bar_start + 10] = PercHit::Kick;
                                self.perc_pat[bar_start + 12] = PercHit::Snare;
                                self.perc_pat[bar_start + 14] = PercHit::Snare;
                            }
                            _ => {
                                self.perc_pat[bar_start + 11] = PercHit::Kick;
                                self.perc_pat[bar_start + 12] = PercHit::Snare;
                                self.perc_pat[bar_start + 13] = PercHit::Snare;
                                self.perc_pat[bar_start + 14] = PercHit::Kick;
                                self.perc_pat[bar_start + 15] = PercHit::Hat;
                            }
                        }
                    }
                }
                BgmMode::Boss => {
                    for s in 0..STEPS_PER_BAR {
                        self.perc_pat[bar_start + s] = match s {
                            0 | 2 | 6 | 8 | 10 => PercHit::Kick,
                            4 | 12 | 14 => PercHit::Snare,
                            _ => PercHit::Hat,
                        };
                    }
                    if is_fill_bar {
                        self.perc_pat[bar_start + 10] = PercHit::Snare;
                        self.perc_pat[bar_start + 12] = PercHit::Snare;
                        self.perc_pat[bar_start + 13] = PercHit::Snare;
                        self.perc_pat[bar_start + 14] = PercHit::Kick;
                        self.perc_pat[bar_start + 15] = PercHit::Snare;
                    }
                }
            }
        }

        // Guarantee consecutive sections never produce an identical 4-bar lead melody.
        if self.section_counter > 0 && self.lead_pat == prev_lead {
            let tweak_bar = (self.section_counter as usize) % 4;
            let tweak_deg = (chords[tweak_bar] as i32) + section_deg_lift + 4;
            let tweak_step = tweak_bar * STEPS_PER_BAR + 6;
            self.lead_pat[tweak_step] = degree_to_midi(root, scale, tweak_deg, 1);
            let tweak_step2 = tweak_bar * STEPS_PER_BAR + 14;
            self.lead_pat[tweak_step2] = degree_to_midi(root, scale, tweak_deg + 2, 1);
        }
    }

    fn apply_mode_swap(&mut self, next: BgmMode) {
        let prev = self.mode;
        self.mode = next;
        self.pending_mode = None;
        self.calm_hysteresis_remaining = 0;
        self.step_index = 0;
        self.step_accum = 0;
        self.section = match next {
            BgmMode::CryptCalm => SectionKind::A,
            BgmMode::Combat => SectionKind::A,
            BgmMode::Boss => SectionKind::C,
        };
        self.section_counter = self.section_counter.wrapping_add(1);
        self.rng_state = seed_rng(
            self.biome,
            self.biome_seed,
            next,
            self.section_counter as u64,
        );
        self.recompute_rates();
        self.compose_current_section();

        // Crisp key-matched power-fifth stinger when snapping into Combat or Boss!
        if (prev == BgmMode::CryptCalm && next == BgmMode::Combat) || next == BgmMode::Boss {
            let root = self.biome_spec().root_midi as f32 + 12.0;
            self.stinger_hz_a = midi_to_hz(root);
            self.stinger_hz_b = midi_to_hz(root + if next == BgmMode::Boss { 6.0 } else { 7.0 });
            self.stinger_env = 1.0;
            self.stinger_age = 0.0;
            self.stinger_osc_a.reset_phase();
            self.stinger_osc_b.reset_phase();
        }

        self.trigger_step(0);
    }

    fn trigger_step(&mut self, step: usize) {
        let idx = step % STEPS_PER_PATTERN;

        let lead_note = self.lead_pat[idx];
        if lead_note >= 0 {
            self.lead_hz = midi_to_hz(lead_note as f32);
            self.lead_env = 1.0;
            self.lead_age = 0.0;
        }

        let mut arp_note = self.arp_pat[idx];
        // Intensity layer 1+: fill offbeat rests in Calm/Combat arps for driving energy.
        if arp_note < 0 && self.intensity >= 1 && idx % 2 == 1 {
            let prev = self.arp_pat[idx.saturating_sub(1)];
            if prev >= 0 {
                arp_note = (prev + 7).min(95); // crisp 5th harmonic fill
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
            let oct_shift = if matches!(self.section, SectionKind::C | SectionKind::ADoublePrime) {
                19
            } else {
                12
            };
            self.extra_arp_hz = midi_to_hz((arp_note + oct_shift).min(96) as f32);
            self.extra_arp_env = 0.85;
            self.extra_arp_age = 0.0;
        }

        let bass_note = self.bass_pat[idx];
        if bass_note >= 0 {
            self.bass_hz = midi_to_hz(bass_note as f32);
            self.bass_env = 1.0;
            self.bass_age = 0.0;
        }

        let mut perc = self.perc_pat[idx];
        // Intensity percussion layering.
        if perc == PercHit::None {
            if self.mode != BgmMode::CryptCalm && self.intensity >= 1 && (idx % 2 == 1) {
                perc = PercHit::Hat;
            }
            if self.intensity >= 2 && idx >= 60 && idx % 2 == 0 {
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

    /// Render a single stereo `(L, R)` BGM sample. 100% zero-allocation.
    #[inline]
    pub fn next_stereo(&mut self) -> (f32, f32) {
        let sr = self.sample_rate;
        let dt = 1.0 / sr;
        self.sample_clock = self.sample_clock.wrapping_add(1);

        // Smooth ~8ms enable/disable ramp so toggling BGM never clicks.
        let target_master = if self.enabled { 1.0 } else { 0.0 };
        self.master_env =
            flush_denormal(self.master_env + (target_master - self.master_env) * self.master_ramp_alpha);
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

        // Exact rational integer step clock advancement (zero rounding error at any sample rate).
        self.step_accum += self.step_num;
        if self.step_accum >= self.step_denom {
            self.step_accum -= self.step_denom;
            let next_step = (self.step_index + 1) % STEPS_PER_PATTERN;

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
                    if next_step == 0 {
                        self.advance_section();
                    }
                    self.step_index = next_step;
                    self.trigger_step(next_step);
                }
            } else {
                if next_step == 0 {
                    self.advance_section();
                }
                self.step_index = next_step;
                self.trigger_step(next_step);
            }
        }

        let (lead_duty, arp_duty, lead_gain, arp_gain, bass_gain, perc_gain) = self.channel_gains();
        let mut out_l = 0.0_f32;
        let mut out_r = 0.0_f32;

        // 1. Lead pulse voice (PolyBLEP + delayed vibrato + 2ms de-click attack).
        self.lead_age += dt;
        self.lead_env = flush_denormal(self.lead_env * self.lead_decay_mul);
        if self.lead_hz > 0.0 && self.lead_env > 0.003 {
            let atk = (self.lead_age * 500.0).min(1.0);
            let vib = if self.lead_age > 0.12 {
                let vib_amt = ((self.lead_age - 0.12) * 6.0).min(1.0);
                (self.lead_age * 6.2 * TAU).sin() * 0.008 * vib_amt
            } else {
                0.0
            };
            let hz = self.lead_hz * (1.0 + vib);
            let s = self
                .lead_osc
                .next_sample(Waveform::Pulse(lead_duty), hz, sr)
                * self.lead_env
                * atk
                * lead_gain;
            out_l += s * self.lead_pan.0;
            out_r += s * self.lead_pan.1;
        }

        // 2. Arpeggio / call-and-response pulse voice.
        self.arp_age += dt;
        self.arp_env = flush_denormal(self.arp_env * self.arp_decay_mul);
        if self.arp_hz > 0.0 && self.arp_env > 0.003 {
            let atk = (self.arp_age * 500.0).min(1.0);
            let s = self
                .arp_osc
                .next_sample(Waveform::Pulse(arp_duty), self.arp_hz, sr)
                * self.arp_env
                * atk
                * arp_gain;
            out_l += s * self.arp_pan.0;
            out_r += s * self.arp_pan.1;
        }

        // 2b. High-intensity counter-arpeggio sparkle (strict denormal snap!).
        self.extra_arp_age += dt;
        self.extra_arp_env = flush_denormal(self.extra_arp_env * self.arp_decay_mul);
        if self.extra_arp_hz > 0.0 && self.extra_arp_env > 0.003 {
            let atk = (self.extra_arp_age * 500.0).min(1.0);
            let s = self
                .extra_arp_osc
                .next_sample(Waveform::Pulse(DutyCycle::D12_5), self.extra_arp_hz, sr)
                * self.extra_arp_env
                * atk
                * (arp_gain * 0.55);
            out_l += s * self.extra_arp_pan.0;
            out_r += s * self.extra_arp_pan.1;
        }

        // 3. 4-bit Triangle walking/driving bassline (strictly centered).
        self.bass_age += dt;
        self.bass_env = flush_denormal(self.bass_env * self.bass_decay_mul);
        if self.bass_hz > 0.0 && self.bass_env > 0.004 {
            let atk = (self.bass_age * 500.0).min(1.0);
            let s = self
                .bass_osc
                .next_sample(Waveform::Triangle, self.bass_hz, sr)
                * self.bass_env
                * atk
                * bass_gain;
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
                        * perc_gain;
                    out_l += s * self.perc_pan.0;
                    out_r += s * self.perc_pan.1;
                }
                PercHit::Snare => {
                    let n = self.perc_noise.next_sample(4600.0 - 2200.0 * t, sr, false);
                    let body = self
                        .perc_tri
                        .next_sample(Waveform::Triangle, 195.0 - 95.0 * t, sr);
                    let s = (n * 0.78 + body * 0.35) * env * perc_gain;
                    out_l += s * self.perc_pan.0;
                    out_r += s * self.perc_pan.1;
                }
                PercHit::Kick => {
                    let f = self.kick_hz;
                    self.kick_hz *= self.kick_mul;
                    let s = self.perc_tri.next_sample(Waveform::Triangle, f, sr)
                        * 1.25
                        * env
                        * perc_gain;
                    out_l += s * self.center_pan.0;
                    out_r += s * self.center_pan.1;
                }
                PercHit::None => {}
            }
        }

        // 5. Key-matched combat/boss entry stinger.
        if self.stinger_env > 0.002 {
            self.stinger_age += dt;
            self.stinger_env = flush_denormal(self.stinger_env * self.stinger_decay_mul);
            let atk = (self.stinger_age * 500.0).min(1.0);
            let a = self
                .stinger_osc_a
                .next_sample(Waveform::Pulse(DutyCycle::D25), self.stinger_hz_a, sr);
            let b = self
                .stinger_osc_b
                .next_sample(Waveform::Pulse(DutyCycle::D12_5), self.stinger_hz_b, sr);
            let s = (a * 0.6 + b * 0.4) * self.stinger_env * atk * 0.16;
            out_l += s * self.center_pan.0;
            out_r += s * self.center_pan.1;
        }

        (out_l * self.master_env, out_r * self.master_env)
    }
}
