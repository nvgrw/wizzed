//! Authentic 8-bit NES-inspired oscillators, envelopes, and voice primitives.
//!
//! Pure Rust, zero external audio dependencies, mono `f32` PCM in `[-1.0, 1.0]`.

use std::f32::consts::TAU;

/// NES APU 32-step 4-bit quantized triangle lookup table (values 0..=15).
const NES_TRIANGLE_TABLE: [u8; 32] = [
    15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

/// NES APU pulse wave duty cycles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DutyCycle {
    /// Thin, nasal, reedy timbre (12.5%).
    D12_5,
    /// Classic punchy chiptune lead/arpeggio timbre (25%).
    D25,
    /// Hollow, clarinet-like square wave (50%).
    D50,
}

impl DutyCycle {
    #[inline]
    pub fn ratio(self) -> f32 {
        match self {
            DutyCycle::D12_5 => 0.125,
            DutyCycle::D25 => 0.25,
            DutyCycle::D50 => 0.50,
        }
    }
}

/// Core 8-bit waveform types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Waveform {
    /// Pulse wave with NES duty cycle.
    Pulse(DutyCycle),
    /// 4-bit quantized 32-step NES triangle wave.
    Triangle,
    /// 15-bit NES LFSR noise generator (`periodic = true` gives metallic 93-step loop).
    Noise { periodic: bool },
}

/// Convert a MIDI note number (e.g., 69.0 = A4 = 440 Hz) to frequency in Hz.
#[inline]
pub fn midi_to_hz(note: f32) -> f32 {
    440.0 * 2.0_f32.powf((note - 69.0) / 12.0)
}

/// Authentic 15-bit NES LFSR noise generator with stepped clock divider.
#[derive(Debug, Clone)]
pub struct LfsrNoise {
    shift_reg: u16,
    phase: f32,
}

impl Default for LfsrNoise {
    fn default() -> Self {
        Self::new(0x5A3D)
    }
}

impl LfsrNoise {
    pub fn new(seed: u16) -> Self {
        let shift_reg = if seed & 0x7FFF == 0 { 1 } else { seed & 0x7FFF };
        Self {
            shift_reg,
            phase: 0.0,
        }
    }

    /// Clock the 15-bit LFSR once.
    /// - White noise mode: feedback = bit 0 XOR bit 1 (32,767-step period).
    /// - Periodic mode: feedback = bit 0 XOR bit 6 (93-step metallic buzz).
    #[inline]
    fn step(&mut self, periodic: bool) {
        let tap_bit = if periodic { 6 } else { 1 };
        let feedback = (self.shift_reg & 1) ^ ((self.shift_reg >> tap_bit) & 1);
        self.shift_reg = (self.shift_reg >> 1) | (feedback << 14);
        if self.shift_reg == 0 {
            self.shift_reg = 1;
        }
    }

    /// Generate the next noise sample in `[-1.0, 1.0]`, clocked at `clock_hz`.
    #[inline]
    pub fn next_sample(&mut self, clock_hz: f32, sample_rate: f32, periodic: bool) -> f32 {
        let safe_hz = if clock_hz.is_finite() { clock_hz } else { 440.0 };
        let rate = safe_hz.clamp(40.0, sample_rate * 0.95);
        self.phase += rate / sample_rate;
        let steps = self.phase as u32;
        if steps > 0 {
            self.phase -= steps as f32;
            // Cap steps per sample to guarantee bounded work even for unusual sample rates.
            for _ in 0..steps.min(8) {
                self.step(periodic);
            }
        }
        if (self.shift_reg & 1) != 0 {
            1.0
        } else {
            -1.0
        }
    }
}

/// Stateful 8-bit oscillator supporting pulse, 4-bit triangle, and LFSR noise.
#[derive(Debug, Clone)]
pub struct NesOsc {
    phase: f32,
    noise: LfsrNoise,
}

impl Default for NesOsc {
    fn default() -> Self {
        Self::new(0x3C71)
    }
}

impl NesOsc {
    pub fn new(noise_seed: u16) -> Self {
        Self {
            phase: 0.0,
            noise: LfsrNoise::new(noise_seed),
        }
    }

    pub fn reset_phase(&mut self) {
        self.phase = 0.0;
    }

    /// Render a single mono sample in `[-1.0, 1.0]`.
    #[inline]
    pub fn next_sample(&mut self, waveform: Waveform, freq_hz: f32, sample_rate: f32) -> f32 {
        let safe_hz = if freq_hz.is_finite() { freq_hz } else { 440.0 };
        match waveform {
            Waveform::Pulse(duty) => {
                let f = safe_hz.clamp(16.0, sample_rate * 0.45);
                self.phase = (self.phase + f / sample_rate).fract();
                let d = duty.ratio();
                // Zero-mean pulse so duty cycles < 50% do not introduce DC offset clicks.
                // Scaled to keep peak amplitude cleanly inside [-1.0, 1.0].
                let raw = if self.phase < d { 1.0 - d } else { -d };
                (raw * 1.12).clamp(-1.0, 1.0)
            }
            Waveform::Triangle => {
                let f = safe_hz.clamp(16.0, sample_rate * 0.45);
                self.phase = (self.phase + f / sample_rate).fract();
                let idx = ((self.phase * 32.0) as usize).min(31);
                let step = NES_TRIANGLE_TABLE[idx] as f32;
                (step / 7.5) - 1.0
            }
            Waveform::Noise { periodic } => self.noise.next_sample(safe_hz, sample_rate, periodic),
        }
    }
}

/// Curve shape for pitch envelopes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PitchCurve {
    /// Linear interpolation from start to end frequency.
    Linear,
    /// Exponential pitch glide (natural musical sweep).
    Exp,
    /// Retro stepped quantization across `steps` discrete pitch levels.
    Stepped(u8),
}

/// Pitch envelope with optional chiptune vibrato.
#[derive(Debug, Clone, Copy)]
pub struct PitchEnv {
    pub start_hz: f32,
    pub end_hz: f32,
    pub curve: PitchCurve,
    pub vibrato_hz: f32,
    pub vibrato_depth_cents: f32,
}

impl PitchEnv {
    pub const fn constant(hz: f32) -> Self {
        Self {
            start_hz: hz,
            end_hz: hz,
            curve: PitchCurve::Linear,
            vibrato_hz: 0.0,
            vibrato_depth_cents: 0.0,
        }
    }

    pub const fn sweep(start_hz: f32, end_hz: f32, curve: PitchCurve) -> Self {
        Self {
            start_hz,
            end_hz,
            curve,
            vibrato_hz: 0.0,
            vibrato_depth_cents: 0.0,
        }
    }

    pub const fn with_vibrato(mut self, vibrato_hz: f32, depth_cents: f32) -> Self {
        self.vibrato_hz = vibrato_hz;
        self.vibrato_depth_cents = depth_cents;
        self
    }

    #[inline]
    pub fn eval(&self, progress: f32, elapsed_secs: f32) -> f32 {
        let t = progress.clamp(0.0, 1.0);
        let base_hz = match self.curve {
            PitchCurve::Linear => self.start_hz + (self.end_hz - self.start_hz) * t,
            PitchCurve::Exp => {
                let s = self.start_hz.max(16.0);
                let e = self.end_hz.max(16.0);
                s * (e / s).powf(t)
            }
            PitchCurve::Stepped(steps) => {
                let n = steps.max(1) as f32;
                let qt = ((t * n).floor() / n).clamp(0.0, 1.0);
                let s = self.start_hz.max(16.0);
                let e = self.end_hz.max(16.0);
                s * (e / s).powf(qt)
            }
        };

        if self.vibrato_hz > 0.0 && self.vibrato_depth_cents.abs() > 0.01 {
            let lfo = (elapsed_secs * self.vibrato_hz * TAU).sin();
            let semis = (lfo * self.vibrato_depth_cents) / 100.0;
            base_hz * 2.0_f32.powf(semis / 12.0)
        } else {
            base_hz
        }
    }
}

/// Simple AHDR-style volume envelope with optional 4-bit NES stepping feel.
#[derive(Debug, Clone, Copy)]
pub struct VolumeEnv {
    pub attack_secs: f32,
    pub hold_secs: f32,
    pub decay_secs: f32,
    pub sustain_level: f32,
    pub release_secs: f32,
    /// When true, quantizes gain into 16 discrete NES volume steps during decay.
    pub quantized: bool,
}

impl VolumeEnv {
    /// Crisp percussive / SFX envelope (fast attack, optional hold, decay to zero).
    pub const fn percussive(attack_secs: f32, hold_secs: f32, decay_secs: f32) -> Self {
        Self {
            attack_secs,
            hold_secs,
            decay_secs,
            sustain_level: 0.0,
            release_secs: 0.0,
            quantized: true,
        }
    }

    /// Gate-style note envelope for chimes, fanfares, and BGM notes.
    pub const fn note(
        attack_secs: f32,
        decay_secs: f32,
        sustain_level: f32,
        release_secs: f32,
    ) -> Self {
        Self {
            attack_secs,
            hold_secs: 0.0,
            decay_secs,
            sustain_level,
            release_secs,
            quantized: false,
        }
    }

    /// Evaluate amplitude in `[0.0, 1.0]` given `elapsed_secs` and total `duration_secs`.
    #[inline]
    pub fn eval(&self, elapsed_secs: f32, duration_secs: f32) -> f32 {
        if elapsed_secs < 0.0 || duration_secs <= 0.0 || elapsed_secs >= duration_secs {
            return 0.0;
        }

        let atk = self.attack_secs.max(0.001);
        let rel = self.release_secs.max(0.0);
        let release_start = (duration_secs - rel).max(0.0);

        let mut env = if elapsed_secs < atk {
            elapsed_secs / atk
        } else if elapsed_secs < atk + self.hold_secs {
            1.0
        } else {
            let decay_t = elapsed_secs - atk - self.hold_secs;
            if self.decay_secs <= 0.0001 {
                self.sustain_level
            } else {
                let frac = (decay_t / self.decay_secs).clamp(0.0, 1.0);
                // Slightly curved decay feels punchier on 8-bit hardware.
                let curved = (1.0 - frac) * (1.0 - frac);
                self.sustain_level + (1.0 - self.sustain_level) * curved
            }
        };

        if rel > 0.0001 && elapsed_secs > release_start {
            let rel_frac = ((elapsed_secs - release_start) / rel).clamp(0.0, 1.0);
            env *= 1.0 - rel_frac;
        }

        if self.quantized && elapsed_secs >= atk {
            env = (env * 15.0).round() / 15.0;
        }

        env.clamp(0.0, 1.0)
    }
}

/// A self-contained one-shot 8-bit synthesizer voice with optional delay and 1-pole low-pass filter.
#[derive(Debug, Clone)]
pub struct Voice {
    pub waveform: Waveform,
    pub pitch: PitchEnv,
    pub volume: VolumeEnv,
    pub delay_secs: f32,
    pub duration_secs: f32,
    pub elapsed_secs: f32,
    pub gain: f32,
    pub lp_cutoff_hz: Option<f32>,
    lp_state: f32,
    lp_alpha: f32,
    cached_sr: f32,
    cur_base_hz: f32,
    exp_mul: f32,
    last_step_idx: i32,
    stealing: bool,
    steal_fade: f32,
    osc: NesOsc,
}

impl Voice {
    pub fn new(
        waveform: Waveform,
        pitch: PitchEnv,
        volume: VolumeEnv,
        duration_secs: f32,
        gain: f32,
        seed: u16,
    ) -> Self {
        let start_hz = pitch.start_hz.max(16.0);
        Self {
            waveform,
            pitch,
            volume,
            delay_secs: 0.0,
            duration_secs: duration_secs.max(0.005),
            elapsed_secs: 0.0,
            gain,
            lp_cutoff_hz: None,
            lp_state: 0.0,
            lp_alpha: 1.0,
            cached_sr: 0.0,
            cur_base_hz: start_hz,
            exp_mul: 1.0,
            last_step_idx: -1,
            stealing: false,
            steal_fade: 1.0,
            osc: NesOsc::new(seed),
        }
    }

    pub fn with_delay(mut self, delay_secs: f32) -> Self {
        self.delay_secs = delay_secs.max(0.0);
        self
    }

    pub fn with_lowpass(mut self, cutoff_hz: f32) -> Self {
        self.lp_cutoff_hz = Some(cutoff_hz.max(80.0));
        self.cached_sr = 0.0;
        self
    }

    /// Initiate a click-free 2ms fade-out when stealing this voice slot.
    #[inline]
    pub fn begin_steal_fade(&mut self) {
        self.stealing = true;
    }

    #[inline]
    pub fn is_stealing(&self) -> bool {
        self.stealing
    }

    #[inline]
    pub fn is_finished(&self) -> bool {
        (self.stealing && self.steal_fade <= 0.0)
            || self.elapsed_secs >= self.delay_secs + self.duration_secs
    }

    #[inline]
    pub fn remaining_secs(&self) -> f32 {
        if self.stealing {
            0.0
        } else {
            (self.delay_secs + self.duration_secs - self.elapsed_secs).max(0.0)
        }
    }

    #[inline]
    fn ensure_cached(&mut self, sample_rate: f32) {
        if (self.cached_sr - sample_rate).abs() < 1.0 {
            return;
        }
        self.cached_sr = sample_rate;
        if let Some(cutoff) = self.lp_cutoff_hz {
            self.lp_alpha = (TAU * cutoff / (TAU * cutoff + sample_rate)).clamp(0.002, 1.0);
        }
        if matches!(self.pitch.curve, PitchCurve::Exp) {
            let s = self.pitch.start_hz.max(16.0);
            let e = self.pitch.end_hz.max(16.0);
            let total_samples = (self.duration_secs * sample_rate).max(1.0);
            self.exp_mul = (e / s).powf(1.0 / total_samples);
            let active_t = (self.elapsed_secs - self.delay_secs).clamp(0.0, self.duration_secs);
            self.cur_base_hz = s * (e / s).powf(active_t / self.duration_secs);
        } else {
            self.exp_mul = 1.0;
        }
    }

    /// Advance the voice by one sample and return its contribution.
    #[inline]
    pub fn next_sample(&mut self, sample_rate: f32) -> f32 {
        let dt = 1.0 / sample_rate;
        let active_t = self.elapsed_secs - self.delay_secs;
        self.elapsed_secs += dt;

        if self.stealing {
            // 2ms linear fade-out so stolen voices never click.
            self.steal_fade = (self.steal_fade - dt * 500.0).max(0.0);
            if self.steal_fade <= 0.0 {
                return 0.0;
            }
        }

        if active_t < 0.0 || active_t >= self.duration_secs {
            return 0.0;
        }

        self.ensure_cached(sample_rate);

        let progress = active_t / self.duration_secs;
        let base_hz = match self.pitch.curve {
            PitchCurve::Linear => {
                self.pitch.start_hz + (self.pitch.end_hz - self.pitch.start_hz) * progress
            }
            PitchCurve::Exp => {
                let hz = self.cur_base_hz;
                self.cur_base_hz *= self.exp_mul;
                hz
            }
            PitchCurve::Stepped(steps) => {
                let n = steps.max(1) as f32;
                let step_idx = (progress * n).floor() as i32;
                if step_idx != self.last_step_idx {
                    self.last_step_idx = step_idx;
                    let qt = (step_idx as f32 / n).clamp(0.0, 1.0);
                    let s = self.pitch.start_hz.max(16.0);
                    let e = self.pitch.end_hz.max(16.0);
                    self.cur_base_hz = s * (e / s).powf(qt);
                }
                self.cur_base_hz
            }
        };

        let freq = if self.pitch.vibrato_hz > 0.0 && self.pitch.vibrato_depth_cents.abs() > 0.01 {
            let lfo = (active_t * self.pitch.vibrato_hz * TAU).sin();
            // 2^(cents / 1200) ~= 1 + x + 0.5*x^2 where x = cents * ln(2) / 1200
            let x = lfo * self.pitch.vibrato_depth_cents * (std::f32::consts::LN_2 / 1200.0);
            base_hz * (1.0 + x + 0.5 * x * x)
        } else {
            base_hz
        };

        let env = self.volume.eval(active_t, self.duration_secs);
        let mut s = self.osc.next_sample(self.waveform, freq, sample_rate);

        if self.lp_cutoff_hz.is_some() {
            self.lp_state += self.lp_alpha * (s - self.lp_state);
            s = self.lp_state;
        }

        s * env * self.gain * self.steal_fade
    }
}

/// Simple 1-pole DC blocker (~16 Hz cutoff) so mixed pulse/noise signals stay centered at 0.
#[derive(Debug, Clone, Default)]
pub struct DcBlocker {
    prev_in: f32,
    prev_out: f32,
}

impl DcBlocker {
    #[inline]
    pub fn reset(&mut self) {
        self.prev_in = 0.0;
        self.prev_out = 0.0;
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = x - self.prev_in + 0.996 * self.prev_out;
        self.prev_in = x;
        self.prev_out = y;
        y
    }
}

/// Soft-knee limiter that stays transparent up to +/-0.72 and smoothly saturates
/// peaks inside `[-0.98, 0.98]` so dense combat mixes never harshly clip.
#[inline]
pub fn soft_limit(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    const KNEE: f32 = 0.72;
    const HEADROOM: f32 = 0.26;
    let ax = x.abs();
    if ax <= KNEE {
        x
    } else {
        let over = (ax - KNEE) / HEADROOM;
        let limited = KNEE + HEADROOM * over.tanh();
        limited.copysign(x).clamp(-0.98, 0.98)
    }
}
