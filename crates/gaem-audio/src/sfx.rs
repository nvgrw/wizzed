//! Procedural 8-bit retro SFX synthesizer and continuous channel loops for GAEM.

use std::f32::consts::TAU;

use gaem_proto::{CastMode, ChannelKind, Element, SimEvent};

use crate::osc::{midi_to_hz, DutyCycle, LfsrNoise, NesOsc, PitchCurve, PitchEnv, Voice, VolumeEnv, Waveform};

const MAX_SFX_VOICES: usize = 64;
const HARD_MAX_SFX_VOICES: usize = MAX_SFX_VOICES + 16;
const EVENT_THROTTLE_SLOTS: usize = 8;

/// Manages all active one-shot SFX voices and continuous spell-channel audio.
pub struct SfxEngine {
    voices: Vec<Voice>,
    rng_seed: u16,
    channel: ChannelSynth,
    clock_secs: f32,
    last_event_secs: [f32; EVENT_THROTTLE_SLOTS],
}

impl Default for SfxEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl SfxEngine {
    pub fn new() -> Self {
        Self {
            voices: Vec::with_capacity(HARD_MAX_SFX_VOICES),
            rng_seed: 0x4E53,
            channel: ChannelSynth::new(),
            clock_secs: 0.0,
            last_event_secs: [-10.0; EVENT_THROTTLE_SLOTS],
        }
    }

    pub fn set_channel_sound(&mut self, kind: Option<ChannelKind>) {
        self.channel.set_kind(kind);
    }

    /// Process a batch of simulation events into procedural 8-bit SFX voices.
    pub fn process_events(&mut self, events: &[SimEvent], listener_x: f32, listener_y: f32) {
        for event in events {
            self.trigger_event(event, listener_x, listener_y);
        }
    }

    /// Fast-path expiry while muted: advance voice timers in O(voices) without synthesizing samples.
    pub fn advance_muted(&mut self, num_samples: usize, sample_rate: f32) {
        let dt_total = num_samples as f32 / sample_rate;
        self.clock_secs += dt_total;
        if self.clock_secs > 10_000.0 {
            for t in &mut self.last_event_secs {
                *t = (*t - self.clock_secs).max(-10.0);
            }
            self.clock_secs = 0.0;
        }
        let mut i = 0;
        while i < self.voices.len() {
            self.voices[i].elapsed_secs += dt_total;
            if self.voices[i].is_finished() || self.voices[i].is_stealing() {
                self.voices.swap_remove(i);
            } else {
                i += 1;
            }
        }
        self.channel.advance_muted(dt_total);
    }

    /// Render a single mixed SFX + continuous channel sample.
    #[inline]
    pub fn next_sample(&mut self, sample_rate: f32) -> f32 {
        self.clock_secs += 1.0 / sample_rate;
        if self.clock_secs > 10_000.0 {
            for t in &mut self.last_event_secs {
                *t = (*t - self.clock_secs).max(-10.0);
            }
            self.clock_secs = 0.0;
        }
        let mut sum = self.channel.next_sample(sample_rate);
        let mut i = 0;
        while i < self.voices.len() {
            sum += self.voices[i].next_sample(sample_rate);
            if self.voices[i].is_finished() {
                self.voices.swap_remove(i);
            } else {
                i += 1;
            }
        }
        sum
    }

    #[inline]
    fn allow_throttled(&mut self, slot: usize, min_gap_secs: f32) -> bool {
        if self.clock_secs - self.last_event_secs[slot] < min_gap_secs {
            return false;
        }
        self.last_event_secs[slot] = self.clock_secs;
        true
    }

    #[inline]
    fn next_seed(&mut self) -> u16 {
        // Simple 16-bit xorshift for varied LFSR noise seeds.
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
        let active_count = self.voices.iter().filter(|v| !v.is_stealing()).count();
        if active_count >= MAX_SFX_VOICES {
            // Gracefully fade out (2ms) the non-stealing voice closest to completion so stealing never clicks.
            if let Some((idx, _)) = self
                .voices
                .iter()
                .enumerate()
                .filter(|(_, v)| !v.is_stealing())
                .min_by(|(_, a), (_, b)| a.remaining_secs().total_cmp(&b.remaining_secs()))
            {
                self.voices[idx].begin_steal_fade();
            }
        }
        if self.voices.len() >= HARD_MAX_SFX_VOICES {
            if let Some((idx, _)) = self
                .voices
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.remaining_secs().total_cmp(&b.remaining_secs()))
            {
                self.voices.swap_remove(idx);
            }
        }
        self.voices.push(voice);
    }

    fn spatial_gain(x: f32, y: f32, lx: f32, ly: f32) -> f32 {
        let dx = x - lx;
        let dy = y - ly;
        let dist = (dx * dx + dy * dy).sqrt();
        if !dist.is_finite() || dist <= 4.5 {
            1.0
        } else if dist >= 42.0 {
            0.14
        } else {
            let t = (dist - 4.5) / 37.5;
            let curve = (1.0 - t) * (1.0 - t);
            0.14 + 0.86 * curve
        }
    }

    fn trigger_event(&mut self, event: &SimEvent, lx: f32, ly: f32) {
        match event {
            SimEvent::SpellCast {
                x,
                y,
                elements,
                mode,
                chant: _,
                player_id: _,
            } => {
                if self.allow_throttled(0, 0.025) {
                    let g = Self::spatial_gain(*x, *y, lx, ly);
                    self.play_spell_cast(elements, *mode, g);
                }
            }
            SimEvent::Explosion {
                x,
                y,
                radius,
                element,
            } => {
                if self.allow_throttled(1, 0.032) {
                    let g = Self::spatial_gain(*x, *y, lx, ly);
                    self.play_explosion(*radius, *element, g);
                }
            }
            SimEvent::PrismShatter { x, y, thermal } => {
                if self.allow_throttled(2, 0.032) {
                    let g = Self::spatial_gain(*x, *y, lx, ly);
                    self.play_prism_shatter(*thermal, g);
                }
            }
            SimEvent::BoneCremate { x, y, sabotage } => {
                if *sabotage || self.allow_throttled(3, 0.032) {
                    let g = Self::spatial_gain(*x, *y, lx, ly);
                    self.play_bone_cremate(*sabotage, g);
                }
            }
            SimEvent::HitImpact {
                x,
                y,
                amount,
                friendly_fire,
                heavy,
            } => {
                if self.allow_throttled(4, 0.032) {
                    let g = Self::spatial_gain(*x, *y, lx, ly);
                    self.play_hit_impact(*amount, *friendly_fire, *heavy, g);
                }
            }
            SimEvent::BeamCross { x, y } => {
                if self.allow_throttled(5, 0.045) {
                    let g = Self::spatial_gain(*x, *y, lx, ly);
                    self.play_beam_cross(g);
                }
            }
            SimEvent::SelfFreezeBowl { x, y } => {
                if self.allow_throttled(6, 0.035) {
                    let g = Self::spatial_gain(*x, *y, lx, ly);
                    self.play_self_freeze_bowl(g);
                }
            }
            SimEvent::BoulderCrush { x, y } => {
                if self.allow_throttled(7, 0.035) {
                    let g = Self::spatial_gain(*x, *y, lx, ly);
                    self.play_boulder_crush(g);
                }
            }
            SimEvent::DoorOpened { x, y } => {
                let g = Self::spatial_gain(*x, *y, lx, ly).max(0.55);
                self.play_door_opened(g);
            }
            SimEvent::SecretFound { x, y } => {
                let g = Self::spatial_gain(*x, *y, lx, ly).max(0.75);
                self.play_secret_found(g);
            }
            SimEvent::PlayerDown {
                player_id: _,
                killer_name: _,
                friendly_fire,
                epitaph: _,
            } => {
                self.play_player_down(*friendly_fire);
            }
            SimEvent::PlayerRevived { player_id: _ } => {
                self.play_player_revived();
            }
            SimEvent::RelicPicked {
                player_id: _,
                relic: _,
            } => {
                self.play_relic_picked();
            }
            SimEvent::BossWardBreak { x, y, phase } => {
                let g = Self::spatial_gain(*x, *y, lx, ly).max(0.8);
                self.play_boss_ward_break(*phase, g);
            }
            SimEvent::RunStarted { seed: _, floor } => {
                self.play_run_started(*floor);
            }
            SimEvent::RunVictory {
                floor: _,
                clear_secs: _,
            } => {
                self.play_run_victory();
            }
        }
    }

    fn play_spell_cast(&mut self, elements: &[Element], mode: CastMode, g: f32) {
        let mode_pitch = match mode {
            CastMode::Forward => 1.0,
            CastMode::SelfCast => 1.12,
            CastMode::AoE => 0.88,
        };

        if elements.is_empty() {
            let s = self.next_seed();
            self.push_voice(Voice::new(
                Waveform::Pulse(DutyCycle::D25),
                PitchEnv::sweep(440.0 * mode_pitch, 260.0 * mode_pitch, PitchCurve::Exp),
                VolumeEnv::percussive(0.004, 0.01, 0.09),
                0.11,
                0.22 * g,
                s,
            ));
            return;
        }

        let combo_scale = 1.0 / (elements.len() as f32).sqrt();
        for (idx, elem) in elements.iter().take(4).enumerate() {
            let delay = idx as f32 * 0.022;
            let interval = 2.0_f32.powf((idx as f32 * 3.0) / 12.0) * mode_pitch;
            let amp = 0.28 * g * combo_scale;

            match elem {
                Element::Fire => {
                    // Warm fire burst: low-pass noise whoosh + ember pulse flare.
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
                        .with_delay(delay),
                    );
                }
                Element::Ice => {
                    // Crystalline ice ping: bright 12.5% chime + upper octave sparkle.
                    let s1 = self.next_seed();
                    self.push_voice(
                        Voice::new(
                            Waveform::Pulse(DutyCycle::D12_5),
                            PitchEnv::sweep(1046.5 * interval, 1568.0 * interval, PitchCurve::Stepped(4)),
                            VolumeEnv::percussive(0.002, 0.02, 0.14),
                            0.17,
                            amp * 0.85,
                            s1,
                        )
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
                        .with_delay(delay + 0.015),
                    );
                }
                Element::Shock => {
                    // Sharp shock zap: rapid stepped downward pulse + periodic buzz snap.
                    let s1 = self.next_seed();
                    self.push_voice(
                        Voice::new(
                            Waveform::Pulse(DutyCycle::D12_5),
                            PitchEnv::sweep(1760.0 * interval, 240.0 * interval, PitchCurve::Stepped(7)),
                            VolumeEnv::percussive(0.002, 0.012, 0.11),
                            0.13,
                            amp * 0.9,
                            s1,
                        )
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
                        .with_delay(delay),
                    );
                }
                Element::Shield => {
                    // Resonant shield thud: warm triangle punch + hollow 50% pulse ring.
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
                        .with_delay(delay),
                    );
                }
            }
        }

        // Mode accents: AoE adds a radial shockwave thump; SelfCast adds an inward ward shimmer.
        match mode {
            CastMode::AoE => {
                let s = self.next_seed();
                self.push_voice(Voice::new(
                    Waveform::Triangle,
                    PitchEnv::sweep(140.0, 44.0, PitchCurve::Exp),
                    VolumeEnv::percussive(0.003, 0.025, 0.15),
                    0.18,
                    0.34 * g,
                    s,
                ));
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
                    .with_delay(0.02),
                );
            }
            CastMode::Forward => {}
        }
    }

    fn play_explosion(&mut self, radius: f32, element: Element, g: f32) {
        let size = (radius / 2.2).clamp(0.75, 1.45);
        let dur = 0.34 * size;

        // Low-pass stepped LFSR noise boom.
        let s1 = self.next_seed();
        self.push_voice(
            Voice::new(
                Waveform::Noise { periodic: false },
                PitchEnv::sweep(3400.0, 260.0, PitchCurve::Stepped(8)),
                VolumeEnv::percussive(0.003, 0.05 * size, dur),
                dur + 0.06,
                0.42 * g,
                s1,
            )
            .with_lowpass(1250.0),
        );

        // Dropping 4-bit triangle sub-bass punch.
        let s2 = self.next_seed();
        self.push_voice(Voice::new(
            Waveform::Triangle,
            PitchEnv::sweep(145.0, 32.0, PitchCurve::Exp),
            VolumeEnv::percussive(0.002, 0.04, 0.24 * size),
            0.29 * size,
            0.46 * g,
            s2,
        ));

        // Element flavor accent on the blast.
        let s3 = self.next_seed();
        match element {
            Element::Fire => {
                self.push_voice(
                    Voice::new(
                        Waveform::Pulse(DutyCycle::D25),
                        PitchEnv::sweep(210.0, 58.0, PitchCurve::Stepped(6)),
                        VolumeEnv::percussive(0.004, 0.02, 0.18),
                        0.21,
                        0.20 * g,
                        s3,
                    )
                    .with_lowpass(950.0),
                );
            }
            Element::Ice => {
                self.push_voice(Voice::new(
                    Waveform::Noise { periodic: false },
                    PitchEnv::sweep(9200.0, 3600.0, PitchCurve::Linear),
                    VolumeEnv::percussive(0.002, 0.015, 0.16),
                    0.18,
                    0.22 * g,
                    s3,
                ));
            }
            Element::Shock => {
                self.push_voice(Voice::new(
                    Waveform::Noise { periodic: true },
                    PitchEnv::sweep(4200.0, 520.0, PitchCurve::Stepped(9)),
                    VolumeEnv::percussive(0.002, 0.025, 0.20),
                    0.23,
                    0.26 * g,
                    s3,
                ));
            }
            Element::Shield => {
                self.push_voice(Voice::new(
                    Waveform::Pulse(DutyCycle::D50),
                    PitchEnv::sweep(280.0, 92.0, PitchCurve::Exp),
                    VolumeEnv::percussive(0.003, 0.03, 0.22),
                    0.26,
                    0.22 * g,
                    s3,
                ));
            }
        }
    }

    fn play_prism_shatter(&mut self, thermal: bool, g: f32) {
        // Cascading high-frequency crystalline arpeggio.
        const SHARD_NOTES: [f32; 6] = [88.0, 95.0, 91.0, 98.0, 93.0, 100.0]; // E6..E7 sparkle
        for (i, &midi) in SHARD_NOTES.iter().enumerate() {
            let s = self.next_seed();
            let hz = midi_to_hz(midi);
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
                .with_delay(i as f32 * 0.024),
            );
        }

        // Crisp high-clock glass burst transients.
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
                .with_delay(i as f32 * 0.035),
            );
        }

        if thermal {
            // Violent thermal shock hiss + low crack.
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
                .with_lowpass(3600.0),
            );
        }
    }

    fn play_bone_cremate(&mut self, sabotage: bool, g: f32) {
        // Dry bone rattle (3 quick woody clacks).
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
                .with_delay(i as f32 * 0.038),
            );
        }

        // Rising cremation sizzle.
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
            .with_delay(0.05)
            .with_lowpass(4200.0),
        );

        if sabotage {
            // Dramatic Ritual Sabotage power-chord sting (D4 + A4 + D5 + sub triangle).
            const CHORD: [f32; 3] = [62.0, 69.0, 74.0];
            for (i, &midi) in CHORD.iter().enumerate() {
                let s = self.next_seed();
                let duty = if i == 1 { DutyCycle::D50 } else { DutyCycle::D25 };
                self.push_voice(
                    Voice::new(
                        Waveform::Pulse(duty),
                        PitchEnv::constant(midi_to_hz(midi)).with_vibrato(7.0, 16.0),
                        VolumeEnv::note(0.004, 0.12, 0.55, 0.16),
                        0.42,
                        0.21 * g.max(0.75),
                        s,
                    )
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
                .with_delay(0.04),
            );
        }
    }

    fn play_hit_impact(&mut self, amount: f32, friendly_fire: bool, heavy: bool, g: f32) {
        let weight = (amount / 25.0).clamp(0.6, 1.35) * if heavy { 1.25 } else { 1.0 };

        // Punchy NES hit thud.
        let s1 = self.next_seed();
        self.push_voice(Voice::new(
            Waveform::Triangle,
            PitchEnv::sweep(
                if heavy { 155.0 } else { 210.0 },
                if heavy { 42.0 } else { 62.0 },
                PitchCurve::Exp,
            ),
            VolumeEnv::percussive(0.002, 0.015, if heavy { 0.14 } else { 0.085 }),
            if heavy { 0.16 } else { 0.105 },
            0.34 * g * weight.min(1.2),
            s1,
        ));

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
            .with_lowpass(2400.0),
        );

        if friendly_fire {
            // Quirky high-pitched friendly-fire alarm / "oops!" double blip.
            let s3 = self.next_seed();
            self.push_voice(Voice::new(
                Waveform::Pulse(DutyCycle::D12_5),
                PitchEnv::sweep(880.0, 1245.0, PitchCurve::Stepped(3)),
                VolumeEnv::percussive(0.002, 0.02, 0.055),
                0.08,
                0.24 * g.max(0.65),
                s3,
            ));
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
                .with_delay(0.072),
            );
        }
    }

    fn play_beam_cross(&mut self, g: f32) {
        // Oscillating dual-pulse sci-fi rift warp.
        let s1 = self.next_seed();
        self.push_voice(Voice::new(
            Waveform::Pulse(DutyCycle::D25),
            PitchEnv::sweep(320.0, 960.0, PitchCurve::Exp).with_vibrato(26.0, 140.0),
            VolumeEnv::note(0.015, 0.12, 0.7, 0.14),
            0.42,
            0.24 * g,
            s1,
        ));
        let s2 = self.next_seed();
        self.push_voice(Voice::new(
            Waveform::Pulse(DutyCycle::D12_5),
            PitchEnv::sweep(880.0, 290.0, PitchCurve::Exp).with_vibrato(31.0, 165.0),
            VolumeEnv::note(0.015, 0.12, 0.65, 0.14),
            0.42,
            0.22 * g,
            s2,
        ));
        let s3 = self.next_seed();
        self.push_voice(Voice::new(
            Waveform::Noise { periodic: true },
            PitchEnv::sweep(1400.0, 5200.0, PitchCurve::Exp),
            VolumeEnv::percussive(0.02, 0.08, 0.25),
            0.36,
            0.18 * g,
            s3,
        ));
    }

    fn play_self_freeze_bowl(&mut self, g: f32) {
        // Glossy ice-encase shimmer (rapid crystalline ascending triad).
        const ICE_NOTES: [f32; 4] = [74.0, 78.0, 81.0, 86.0]; // D5-F#5-A5-D6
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
                .with_delay(i as f32 * 0.026),
            );
        }

        // Slick bowling slide whoosh.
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
            .with_delay(0.04),
        );
    }

    fn play_boulder_crush(&mut self, g: f32) {
        // Heavy sub-triangle crunch + stepped low noise slam + rubble bounce.
        let s1 = self.next_seed();
        self.push_voice(Voice::new(
            Waveform::Triangle,
            PitchEnv::sweep(110.0, 28.0, PitchCurve::Exp),
            VolumeEnv::percussive(0.002, 0.05, 0.24),
            0.30,
            0.48 * g,
            s1,
        ));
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
            .with_lowpass(950.0),
        );
        // Secondary rubble crunch.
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
            .with_delay(0.09)
            .with_lowpass(1200.0),
        );
    }

    fn play_door_opened(&mut self, g: f32) {
        // Stone portcullis grind + classic 8-bit dungeon unlock arpeggio.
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
            .with_lowpass(700.0),
        );

        const NOTES: [f32; 4] = [62.0, 65.0, 69.0, 74.0]; // D4 - F4 - A4 - D5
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
                .with_delay(0.04 + i as f32 * 0.075),
            );
        }
    }

    fn play_secret_found(&mut self, g: f32) {
        // Classic 8-bit retro discovery chime (8 sparkling rapid notes + harmony).
        const MELODY: [f32; 8] = [79.0, 78.0, 75.0, 69.0, 68.0, 76.0, 80.0, 84.0];
        for (i, &midi) in MELODY.iter().enumerate() {
            let last = i == MELODY.len() - 1;
            let delay = i as f32 * 0.072;
            let dur = if last { 0.42 } else { 0.085 };
            let s1 = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(DutyCycle::D25),
                    PitchEnv::constant(midi_to_hz(midi)).with_vibrato(if last { 6.5 } else { 0.0 }, 16.0),
                    VolumeEnv::note(0.003, 0.04, 0.72, if last { 0.16 } else { 0.02 }),
                    dur,
                    0.22 * g,
                    s1,
                )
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
                .with_delay(delay),
            );
        }
    }

    fn play_player_down(&mut self, friendly_fire: bool) {
        // Dramatic descending 8-bit defeat slide.
        const STEPS: [f32; 5] = [69.0, 67.0, 65.0, 64.0, 62.0]; // A4 -> D4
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
                .with_delay(i as f32 * 0.095),
            );
        }

        let sb = self.next_seed();
        self.push_voice(Voice::new(
            Waveform::Triangle,
            PitchEnv::sweep(midi_to_hz(57.0), midi_to_hz(38.0), PitchCurve::Exp),
            VolumeEnv::percussive(0.005, 0.10, 0.48),
            0.62,
            0.34,
            sb,
        ));
    }

    fn play_player_revived(&mut self) {
        // Triumphant ascending 8-bit revival arpeggio!
        const NOTES: [f32; 6] = [62.0, 66.0, 69.0, 74.0, 78.0, 86.0]; // D major soaring
        for (i, &midi) in NOTES.iter().enumerate() {
            let last = i == NOTES.len() - 1;
            let delay = i as f32 * 0.055;
            let dur = if last { 0.36 } else { 0.085 };
            let s1 = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(DutyCycle::D25),
                    PitchEnv::constant(midi_to_hz(midi)).with_vibrato(if last { 7.0 } else { 0.0 }, 18.0),
                    VolumeEnv::note(0.003, 0.05, 0.72, if last { 0.14 } else { 0.02 }),
                    dur,
                    0.22,
                    s1,
                )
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
                    .with_delay(delay),
                );
            }
        }
        let sb = self.next_seed();
        self.push_voice(Voice::new(
            Waveform::Triangle,
            PitchEnv::sweep(midi_to_hz(50.0), midi_to_hz(62.0), PitchCurve::Stepped(4)),
            VolumeEnv::note(0.005, 0.08, 0.75, 0.14),
            0.44,
            0.28,
            sb,
        ));
    }

    fn play_relic_picked(&mut self) {
        // Sparkling item-get chime.
        const NOTES: [f32; 5] = [67.0, 71.0, 74.0, 79.0, 83.0]; // G major 7 sparkle
        for (i, &midi) in NOTES.iter().enumerate() {
            let last = i == NOTES.len() - 1;
            let s = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(if i % 2 == 0 { DutyCycle::D12_5 } else { DutyCycle::D25 }),
                    PitchEnv::constant(midi_to_hz(midi)),
                    VolumeEnv::note(0.003, 0.05, 0.7, if last { 0.16 } else { 0.02 }),
                    if last { 0.34 } else { 0.08 },
                    0.21,
                    s,
                )
                .with_delay(i as f32 * 0.06),
            );
        }
    }

    fn play_boss_ward_break(&mut self, phase: u8, g: f32) {
        let phase_shift = (phase.min(4) as f32) * 2.0;

        // Massive metallic shatter: periodic + white LFSR crash + deep bass impact.
        let s1 = self.next_seed();
        self.push_voice(Voice::new(
            Waveform::Noise { periodic: true },
            PitchEnv::sweep(7800.0, 640.0, PitchCurve::Stepped(10)),
            VolumeEnv::percussive(0.002, 0.06, 0.38),
            0.45,
            0.34 * g,
            s1,
        ));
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
            .with_lowpass(4800.0),
        );
        let s3 = self.next_seed();
        self.push_voice(Voice::new(
            Waveform::Triangle,
            PitchEnv::sweep(165.0, 34.0, PitchCurve::Exp),
            VolumeEnv::percussive(0.002, 0.05, 0.30),
            0.36,
            0.44 * g,
            s3,
        ));

        // Heroic staggered chord burst.
        const HEROIC: [f32; 4] = [62.0, 69.0, 74.0, 81.0]; // D4-A4-D5-A5
        for (i, &midi) in HEROIC.iter().enumerate() {
            let s = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(if i % 2 == 0 { DutyCycle::D25 } else { DutyCycle::D50 }),
                    PitchEnv::constant(midi_to_hz(midi + phase_shift)).with_vibrato(7.5, 18.0),
                    VolumeEnv::note(0.004, 0.14, 0.65, 0.22),
                    0.56,
                    0.18 * g,
                    s,
                )
                .with_delay(0.06 + i as f32 * 0.032),
            );
        }
    }

    fn play_run_started(&mut self, floor: u8) {
        // Ominous dungeon descent horn/chime.
        let shift = ((floor.saturating_sub(1)).min(6) as f32) * 1.0;
        const NOTES: [(f32, f32, f32); 3] = [
            (50.0, 0.00, 0.16), // D3
            (57.0, 0.13, 0.16), // A3
            (62.0, 0.26, 0.38), // D4
        ];
        for &(midi, delay, dur) in &NOTES {
            let s = self.next_seed();
            self.push_voice(
                Voice::new(
                    Waveform::Pulse(DutyCycle::D50),
                    PitchEnv::constant(midi_to_hz(midi + shift)),
                    VolumeEnv::note(0.005, 0.06, 0.7, 0.12),
                    dur,
                    0.22,
                    s,
                )
                .with_delay(delay),
            );
        }
        let sb = self.next_seed();
        self.push_voice(Voice::new(
            Waveform::Triangle,
            PitchEnv::constant(midi_to_hz(38.0 + shift)),
            VolumeEnv::note(0.01, 0.15, 0.7, 0.18),
            0.55,
            0.30,
            sb,
        ));
    }

    fn play_run_victory(&mut self) {
        // Classic 8-bit victory fanfare! (D major triumphant brassy motif)
        const LEAD: [(f32, f32, f32); 7] = [
            (74.0, 0.00, 0.11), // D5
            (74.0, 0.12, 0.11), // D5
            (74.0, 0.24, 0.11), // D5
            (78.0, 0.36, 0.22), // F#5
            (76.0, 0.60, 0.14), // E5
            (78.0, 0.76, 0.14), // F#5
            (86.0, 0.92, 0.58), // D6!!
        ];
        const HARM: [(f32, f32, f32); 4] = [
            (69.0, 0.00, 0.34), // A4
            (74.0, 0.36, 0.22), // D5
            (73.0, 0.60, 0.30), // C#5
            (81.0, 0.92, 0.58), // A5
        ];
        const BASS: [(f32, f32, f32); 4] = [
            (50.0, 0.00, 0.34), // D3
            (47.0, 0.36, 0.22), // B2
            (45.0, 0.60, 0.30), // A2
            (50.0, 0.92, 0.58), // D3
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
                .with_delay(delay),
            );
        }
        // Crisp retro snare hits on key fanfare beats.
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
                .with_delay(delay),
            );
        }
    }
}

/// Continuous synthesizer for held spell channels (`ShockBeam`, `CryoBeam`, `Flamethrower`).
struct ChannelSynth {
    active_kind: Option<ChannelKind>,
    last_kind: ChannelKind,
    env: f32,
    time: f32,
    osc_a: NesOsc,
    osc_b: NesOsc,
    noise_main: LfsrNoise,
    noise_crackle: LfsrNoise,
    lp_state: f32,
}

impl ChannelSynth {
    fn new() -> Self {
        Self {
            active_kind: None,
            last_kind: ChannelKind::ShockBeam,
            env: 0.0,
            time: 0.0,
            osc_a: NesOsc::new(0x1357),
            osc_b: NesOsc::new(0x2468),
            noise_main: LfsrNoise::new(0x6B1D),
            noise_crackle: LfsrNoise::new(0x3F91),
            lp_state: 0.0,
        }
    }

    fn set_kind(&mut self, kind: Option<ChannelKind>) {
        if let Some(k) = kind {
            if self.active_kind != Some(k) && self.last_kind != k {
                // Reset filter state & gently dip envelope to avoid clicks when switching channel types.
                self.lp_state = 0.0;
                self.env = self.env.min(0.15);
            }
            self.last_kind = k;
        }
        self.active_kind = kind;
    }

    fn advance_muted(&mut self, dt_total: f32) {
        self.time = (self.time + dt_total).rem_euclid(3600.0);
        if self.active_kind.is_none() {
            self.env = 0.0;
            self.lp_state = 0.0;
        }
    }

    #[inline]
    fn next_sample(&mut self, sample_rate: f32) -> f32 {
        let target = if self.active_kind.is_some() { 1.0 } else { 0.0 };
        let dt = 1.0 / sample_rate;
        // Click-free 22ms attack / 45ms release ramp.
        let rate = if target > self.env { 45.0 } else { 22.0 };
        self.env += (target - self.env) * (rate * dt).min(1.0);
        if self.env < 0.0005 && target == 0.0 {
            self.env = 0.0;
            return 0.0;
        }

        self.time += dt;
        if self.time >= 3600.0 {
            self.time -= 3600.0;
        }
        let kind = self.active_kind.unwrap_or(self.last_kind);

        let raw = match kind {
            ChannelKind::ShockBeam => {
                // Buzzing dual-pulse with rapid electric flutter + metallic periodic crackle.
                let flutter = (self.time * 34.0 * TAU).sin();
                let jitter = (self.time * 13.0 * TAU).sin() * 28.0;
                let fa = 240.0 + flutter * 42.0 + jitter;
                let fb = 362.0 - flutter * 35.0;
                let pa = self.osc_a.next_sample(Waveform::Pulse(DutyCycle::D12_5), fa, sample_rate);
                let pb = self.osc_b.next_sample(Waveform::Pulse(DutyCycle::D25), fb, sample_rate);
                let crackle = self.noise_crackle.next_sample(3400.0 + flutter * 900.0, sample_rate, true);
                let gate = if (self.time * 22.0 * TAU).sin() > 0.35 { 0.28 } else { 0.08 };
                pa * 0.14 + pb * 0.11 + crackle * gate
            }
            ChannelKind::CryoBeam => {
                // Shimmering crystalline tremolo + airy frost hiss.
                let trem = 0.65 + 0.35 * (self.time * 14.0 * TAU).sin();
                let shimmer = (self.time * 7.5 * TAU).sin() * 18.0;
                let p1 = self
                    .osc_a
                    .next_sample(Waveform::Pulse(DutyCycle::D12_5), 1174.66 + shimmer, sample_rate);
                let p2 = self
                    .osc_b
                    .next_sample(Waveform::Pulse(DutyCycle::D25), 1760.0 - shimmer * 0.7, sample_rate);
                let hiss = self.noise_main.next_sample(9600.0, sample_rate, false);
                // Simple high-ish filtered airiness.
                let alpha = (TAU * 3800.0 / (TAU * 3800.0 + sample_rate)).clamp(0.01, 1.0);
                self.lp_state += alpha * (hiss - self.lp_state);
                (p1 * 0.11 + p2 * 0.08) * trem + self.lp_state * 0.10
            }
            ChannelKind::Flamethrower => {
                // Roaring low-pass filtered LFSR noise + intermittent spark crackle + sub rumble.
                let flicker = 0.5 + 0.5 * (self.time * 11.0 * TAU).sin();
                let roar_raw = self
                    .noise_main
                    .next_sample(1650.0 + flicker * 850.0, sample_rate, false);
                let cutoff = 680.0 + flicker * 520.0;
                let alpha = (TAU * cutoff / (TAU * cutoff + sample_rate)).clamp(0.005, 1.0);
                self.lp_state += alpha * (roar_raw - self.lp_state);

                let rumble = self
                    .osc_a
                    .next_sample(Waveform::Triangle, 68.0 + flicker * 14.0, sample_rate);

                let pop_noise = self.noise_crackle.next_sample(6400.0, sample_rate, false);
                let crackle_env = ((self.time * 29.0 * TAU).sin() * (self.time * 17.0 * TAU).cos()).max(0.0);
                let pop = if crackle_env > 0.72 { pop_noise * 0.14 } else { 0.0 };

                self.lp_state * 0.28 + rumble * 0.11 + pop
            }
        };

        raw * self.env
    }
}
