//! Studio-grade 8-bit NES-inspired stereo oscillators, smoothed envelopes,
//! constant-power panning, DC blocking, and a zero-alloc 3ms lookahead limiter.
//!
//! Pure Rust, zero external audio dependencies, 100% allocation-free per sample.

use std::f32::consts::{FRAC_PI_4, LN_2, TAU};

/// NES APU 32-step 4-bit quantized triangle lookup table (values 0..=15).
/// Intentionally kept authentically stepped (not band-limited) for retro crunch.
const NES_TRIANGLE_TABLE: [u8; 32] = [
    15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

/// Narrow stereo pan clamp (`±0.55`) tuned for phone speakers and shared co-op cameras.
pub const MAX_PAN: f32 = 0.55;

/// Constant-power stereo pan law clamped to `±0.55` (`L^2 + R^2 == 1.0`).
#[inline]
pub fn constant_power_pan(pan: f32) -> (f32, f32) {
    let p = if pan.is_finite() {
        pan.clamp(-MAX_PAN, MAX_PAN)
    } else {
        0.0
    };
    let angle = (p + 1.0) * FRAC_PI_4;
    (angle.cos(), angle.sin())
}

/// Snap subnormal/denormal floats to strict `0.0` to prevent CPU/WASM pipeline stalls.
#[inline]
pub fn flush_denormal(x: f32) -> f32 {
    if x.abs() < 1.0e-20 {
        0.0
    } else {
        x
    }
}

/// 2nd-order PolyBLEP residual for band-limiting step discontinuities on pulse edges.
#[inline]
fn poly_blep(t: f64, dt: f64) -> f64 {
    if t < dt {
        let x = t / dt;
        x + x - x * x - 1.0
    } else if t > 1.0 - dt {
        let x = (t - 1.0) / dt;
        x * x + x + x + 1.0
    } else {
        0.0
    }
}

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
    pub fn ratio(self) -> f64 {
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
    /// PolyBLEP anti-aliased pulse wave with NES duty cycle.
    Pulse(DutyCycle),
    /// 4-bit quantized 32-step NES triangle wave (authentically stepped).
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
    phase: f64,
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
        let rate = safe_hz.clamp(40.0, sample_rate * 0.95) as f64;
        self.phase += rate / (sample_rate as f64);
        let steps = self.phase as u32;
        if steps > 0 {
            self.phase -= steps as f64;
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

/// Stateful 8-bit oscillator with `f64` subtraction-wrapped phase accumulators,
/// dual-edge PolyBLEP pulse anti-aliasing, 4-bit stepped triangle, and LFSR noise.
#[derive(Debug, Clone)]
pub struct NesOsc {
    phase: f64,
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
                let f = safe_hz.clamp(16.0, sample_rate * 0.45) as f64;
                let dt = f / (sample_rate as f64);
                self.phase += dt;
                if self.phase >= 1.0 {
                    self.phase -= 1.0;
                }
                let d = duty.ratio();
                // Zero-mean pulse has unit step height (1.0, not 2.0), so scale the +/-2.0
                // PolyBLEP residual by 0.5 on BOTH rising (0.0) and falling (d) edges.
                let mut raw = if self.phase < d { 1.0 - d } else { -d };
                raw += 0.5 * poly_blep(self.phase, dt);
                let shifted = if self.phase >= d {
                    self.phase - d
                } else {
                    self.phase - d + 1.0
                };
                raw -= 0.5 * poly_blep(shifted, dt);
                ((raw * 1.12) as f32).clamp(-1.0, 1.0)
            }
            Waveform::Triangle => {
                let f = safe_hz.clamp(16.0, sample_rate * 0.45) as f64;
                let dt = f / (sample_rate as f64);
                self.phase += dt;
                if self.phase >= 1.0 {
                    self.phase -= 1.0;
                }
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

    pub fn scaled(mut self, pitch_mult: f32) -> Self {
        let m = pitch_mult.clamp(0.5, 2.0);
        self.start_hz *= m;
        self.end_hz *= m;
        self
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

/// A self-contained one-shot stereo 8-bit synthesizer voice with 1.5ms envelope
/// de-zippering, optional delay, constant-power pan, and 1-pole low-pass filter.
#[derive(Debug, Clone)]
pub struct Voice {
    pub waveform: Waveform,
    pub pitch: PitchEnv,
    pub volume: VolumeEnv,
    pub delay_secs: f32,
    pub duration_secs: f32,
    pub elapsed_secs: f32,
    pub gain: f32,
    pub pan_l: f32,
    pub pan_r: f32,
    pub lp_cutoff_hz: Option<f32>,
    lp_state: f32,
    lp_alpha: f32,
    env_smooth: f32,
    env_lp_alpha: f32,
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
        let (pan_l, pan_r) = constant_power_pan(0.0);
        Self {
            waveform,
            pitch,
            volume,
            delay_secs: 0.0,
            duration_secs: duration_secs.max(0.005),
            elapsed_secs: 0.0,
            gain,
            pan_l,
            pan_r,
            lp_cutoff_hz: None,
            lp_state: 0.0,
            lp_alpha: 1.0,
            env_smooth: 0.0,
            env_lp_alpha: 1.0,
            cached_sr: 0.0,
            cur_base_hz: start_hz,
            exp_mul: 1.0,
            last_step_idx: -1,
            stealing: false,
            steal_fade: 1.0,
            osc: NesOsc::new(seed),
        }
    }

    pub fn with_pan(mut self, pan: f32) -> Self {
        let (l, r) = constant_power_pan(pan);
        self.pan_l = l;
        self.pan_r = r;
        self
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
            || self.elapsed_secs >= self.delay_secs + self.duration_secs + 0.006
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
        // ~1.5ms one-pole lowpass on envelope output to eliminate 16-step zipper noise.
        self.env_lp_alpha = (1.0 - (-1.0 / (0.0015 * sample_rate)).exp()).clamp(0.005, 1.0);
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

    /// Advance the voice by one sample and return its stereo `(L, R)` contribution.
    #[inline]
    pub fn next_stereo(&mut self, sample_rate: f32) -> (f32, f32) {
        let dt = 1.0 / sample_rate;
        let active_t = self.elapsed_secs - self.delay_secs;
        self.elapsed_secs += dt;

        if self.stealing {
            self.steal_fade = (self.steal_fade - dt * 500.0).max(0.0);
            if self.steal_fade <= 0.0 {
                return (0.0, 0.0);
            }
        }

        if active_t < 0.0 {
            return (0.0, 0.0);
        }

        self.ensure_cached(sample_rate);

        let target_env = if active_t < self.duration_secs {
            self.volume.eval(active_t, self.duration_secs)
        } else {
            0.0
        };
        self.env_smooth = flush_denormal(self.env_smooth + self.env_lp_alpha * (target_env - self.env_smooth));
        if self.env_smooth < 1e-5 && target_env == 0.0 {
            self.env_smooth = 0.0;
            return (0.0, 0.0);
        }

        let progress = (active_t / self.duration_secs).clamp(0.0, 1.0);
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
            let x = lfo * self.pitch.vibrato_depth_cents * (LN_2 / 1200.0);
            base_hz * (1.0 + x + 0.5 * x * x)
        } else {
            base_hz
        };

        let mut s = self.osc.next_sample(self.waveform, freq, sample_rate);
        if self.lp_cutoff_hz.is_some() {
            self.lp_state = flush_denormal(self.lp_state + self.lp_alpha * (s - self.lp_state));
            s = self.lp_state;
        }

        let mono = s * self.env_smooth * self.gain * self.steal_fade;
        (mono * self.pan_l, mono * self.pan_r)
    }
}

/// Simple 1-pole DC blocker (~16 Hz cutoff) so mixed pulse/noise signals stay centered at 0.
#[derive(Debug, Clone)]
pub struct DcBlocker {
    prev_in: f32,
    prev_out: f32,
    coeff: f32,
}

impl Default for DcBlocker {
    fn default() -> Self {
        Self::new(44100.0)
    }
}

impl DcBlocker {
    pub fn new(sample_rate: f32) -> Self {
        let mut b = Self {
            prev_in: 0.0,
            prev_out: 0.0,
            coeff: 0.996,
        };
        b.set_sample_rate(sample_rate);
        b
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        // ~16 Hz 1-pole high-pass pole independent of sample rate.
        self.coeff = (-TAU * 16.0 / sample_rate.max(8000.0)).exp().clamp(0.95, 0.9995);
    }

    #[inline]
    pub fn reset(&mut self) {
        self.prev_in = 0.0;
        self.prev_out = 0.0;
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let safe_x = if x.is_finite() { x } else { 0.0 };
        let y = flush_denormal(safe_x - self.prev_in + self.coeff * self.prev_out);
        self.prev_in = safe_x;
        self.prev_out = y;
        y
    }
}

/// Stereo DC blocker pair.
#[derive(Debug, Clone)]
pub struct StereoDcBlocker {
    left: DcBlocker,
    right: DcBlocker,
}

impl StereoDcBlocker {
    pub fn new(sample_rate: f32) -> Self {
        Self {
            left: DcBlocker::new(sample_rate),
            right: DcBlocker::new(sample_rate),
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.left.set_sample_rate(sample_rate);
        self.right.set_sample_rate(sample_rate);
    }

    pub fn reset(&mut self) {
        self.left.reset();
        self.right.reset();
    }

    #[inline]
    pub fn process(&mut self, l: f32, r: f32) -> (f32, f32) {
        (self.left.process(l), self.right.process(r))
    }
}

/// Fixed-capacity stereo 3ms lookahead peak limiter (~100ms release, ceiling `<= 0.96`).
/// Uses an O(1) amortized monotonic sliding-window max deque — zero heap allocations.
const LIMITER_BUF_CAP: usize = 512; // power-of-two bitmask, covers 3ms up to >160 kHz
const LIMITER_BUF_MASK: usize = LIMITER_BUF_CAP - 1;
pub const LIMITER_CEILING: f32 = 0.96;

pub struct LookaheadLimiter {
    ring_l: [f32; LIMITER_BUF_CAP],
    ring_r: [f32; LIMITER_BUF_CAP],
    write_idx: usize,
    delay_samples: usize,
    sample_idx: u64,
    // Monotonic decreasing deque of `(sample_idx, peak)` in fixed ring storage.
    deq_idx: [u64; LIMITER_BUF_CAP],
    deq_val: [f32; LIMITER_BUF_CAP],
    deq_head: usize,
    deq_len: usize,
    gain: f32,
    atk_alpha: f32,
    rel_alpha: f32,
}

impl LookaheadLimiter {
    pub fn new(sample_rate: f32) -> Self {
        let mut lim = Self {
            ring_l: [0.0; LIMITER_BUF_CAP],
            ring_r: [0.0; LIMITER_BUF_CAP],
            write_idx: 0,
            delay_samples: 132,
            sample_idx: 0,
            deq_idx: [0; LIMITER_BUF_CAP],
            deq_val: [0.0; LIMITER_BUF_CAP],
            deq_head: 0,
            deq_len: 0,
            gain: 1.0,
            atk_alpha: 0.05,
            rel_alpha: 0.0002,
        };
        lim.set_sample_rate(sample_rate);
        lim
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(8000.0);
        // 3.0 ms lookahead delay.
        self.delay_samples = ((sr * 0.003).round() as usize).clamp(16, LIMITER_BUF_CAP - 1);
        // Attack completes well within the 3ms lookahead window (~0.6ms time constant).
        self.atk_alpha = (1.0 - (-1.0 / (0.0006 * sr)).exp()).clamp(0.01, 1.0);
        // Smooth musical ~100ms release.
        self.rel_alpha = (1.0 - (-1.0 / (0.100 * sr)).exp()).clamp(0.00005, 0.2);
        self.reset();
    }

    pub fn reset(&mut self) {
        self.ring_l.fill(0.0);
        self.ring_r.fill(0.0);
        self.write_idx = 0;
        self.sample_idx = 0;
        self.deq_head = 0;
        self.deq_len = 0;
        self.gain = 1.0;
    }

    #[inline]
    pub fn process(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let l = if in_l.is_finite() { in_l } else { 0.0 };
        let r = if in_r.is_finite() { in_r } else { 0.0 };
        let peak = l.abs().max(r.abs());

        // Write into lookahead delay line.
        self.ring_l[self.write_idx] = l;
        self.ring_r[self.write_idx] = r;

        // Read sample delayed by `delay_samples`.
        let read_idx = (self.write_idx + LIMITER_BUF_CAP - self.delay_samples) & LIMITER_BUF_MASK;
        let dl = self.ring_l[read_idx];
        let dr = self.ring_r[read_idx];

        self.write_idx = (self.write_idx + 1) & LIMITER_BUF_MASK;

        // Maintain O(1) sliding window max over the lookahead window.
        let cur = self.sample_idx;
        self.sample_idx = self.sample_idx.wrapping_add(1);

        while self.deq_len > 0 {
            let back = (self.deq_head + self.deq_len - 1) & LIMITER_BUF_MASK;
            if self.deq_val[back] <= peak {
                self.deq_len -= 1;
            } else {
                break;
            }
        }
        if self.deq_len < LIMITER_BUF_CAP {
            let push_pos = (self.deq_head + self.deq_len) & LIMITER_BUF_MASK;
            self.deq_idx[push_pos] = cur;
            self.deq_val[push_pos] = peak;
            self.deq_len += 1;
        }

        let win = self.delay_samples as u64;
        while self.deq_len > 0 {
            let front_idx = self.deq_idx[self.deq_head];
            if cur.saturating_sub(front_idx) > win {
                self.deq_head = (self.deq_head + 1) & LIMITER_BUF_MASK;
                self.deq_len -= 1;
            } else {
                break;
            }
        }

        let win_peak = if self.deq_len > 0 {
            self.deq_val[self.deq_head]
        } else {
            peak
        };

        let target_gain = if win_peak > LIMITER_CEILING {
            LIMITER_CEILING / win_peak
        } else {
            1.0
        };

        if target_gain < self.gain {
            self.gain += self.atk_alpha * (target_gain - self.gain);
        } else {
            self.gain += self.rel_alpha * (target_gain - self.gain);
        }

        // Strict ceiling safety guard (guarantees no sample ever exceeds LIMITER_CEILING).
        let delayed_peak = dl.abs().max(dr.abs());
        let eff_gain = if delayed_peak * self.gain > LIMITER_CEILING && delayed_peak > 1e-9 {
            let cap_g = LIMITER_CEILING / delayed_peak;
            self.gain = self.gain.min(cap_g);
            cap_g
        } else {
            self.gain
        };

        (
            (dl * eff_gain).clamp(-LIMITER_CEILING, LIMITER_CEILING),
            (dr * eff_gain).clamp(-LIMITER_CEILING, LIMITER_CEILING),
        )
    }
}
