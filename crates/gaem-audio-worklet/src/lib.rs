//! Standalone zero-`wasm-bindgen` AudioWorklet WASM module for GAEM.
//!
//! Exports a minimal `extern "C"` ABI with a statically allocated stereo output buffer
//! (`[f32; 512]`, up to 256 interleaved stereo frames per quantum) so `AudioWorkletProcessor`
//! runs event-driven chiptune synthesis on the dedicated audio thread with ~3ms latency,
//! zero `SharedArrayBuffer`, zero strings, and zero per-frame allocations.

use std::cell::UnsafeCell;

use gaem_audio::{AudioEngine, BgmMode};

const MAX_FRAMES: usize = 256;
const STEREO_BUF_LEN: usize = MAX_FRAMES * 2;

struct WorkletState {
    engine: Option<AudioEngine>,
    out_buf: [f32; STEREO_BUF_LEN],
}

struct SyncCell<T>(UnsafeCell<T>);

// SAFETY: AudioWorkletGlobalScope executes on a single dedicated audio thread in WASM.
unsafe impl<T> Sync for SyncCell<T> {}

static STATE: SyncCell<WorkletState> = SyncCell(UnsafeCell::new(WorkletState {
    engine: None,
    out_buf: [0.0; STEREO_BUF_LEN],
}));

#[inline]
fn with_state<R>(f: impl FnOnce(&mut WorkletState) -> R) -> R {
    // SAFETY: Single-threaded WASM audio worklet environment; no re-entrant calls.
    let state = unsafe { &mut *STATE.0.get() };
    f(state)
}

#[inline]
fn ensure_engine(state: &mut WorkletState) -> &mut AudioEngine {
    state.engine.get_or_insert_with(|| AudioEngine::new(48000.0))
}

/// Initialize (or re-rate) the worklet synthesizer for the AudioContext's exact sample rate.
#[no_mangle]
pub extern "C" fn audio_init(sample_rate: u32) {
    let sr = (sample_rate as f32).clamp(8000.0, 192000.0);
    with_state(|state| {
        if let Some(engine) = state.engine.as_mut() {
            engine.set_sample_rate(sr);
        } else {
            state.engine = Some(AudioEngine::new(sr));
        }
    });
}

/// Enable or disable BGM and SFX independently (`0 = off`, non-zero = on).
#[no_mangle]
pub extern "C" fn audio_set_gains(bgm_on: u32, sfx_on: u32) {
    with_state(|state| {
        let engine = ensure_engine(state);
        let bgm = bgm_on != 0;
        let sfx = sfx_on != 0;
        engine.set_bgm_enabled(bgm);
        engine.set_sfx_enabled(sfx);
        engine.set_muted(!bgm && !sfx);
    });
}

/// Set BGM musical mode (`0 = Calm`, `1 = Combat`, `2 = Boss`) and enemy count intensity.
#[no_mangle]
pub extern "C" fn audio_set_bgm(mode: u32, intensity: u32) {
    let bgm_mode = match mode {
        1 => BgmMode::Combat,
        2 => BgmMode::Boss,
        _ => BgmMode::CryptCalm,
    };
    let enemies = intensity.min(u8::MAX as u32) as u8;
    with_state(|state| {
        let engine = ensure_engine(state);
        engine.set_bgm_mode(bgm_mode);
        engine.set_bgm_intensity(enemies);
    });
}

/// Set active biome (`0=HighlandRuins, 1=AutumnSanctuary, 2=MidnightCrypt, 3=ObsidianCitadel`)
/// and deterministic procedural composer seed.
#[no_mangle]
pub extern "C" fn audio_set_biome(biome: u32, seed: u32) {
    let biome_id = (biome % 4) as u8;
    with_state(|state| {
        let engine = ensure_engine(state);
        engine.set_biome(biome_id, seed);
    });
}

/// Set continuous spell beam audio (`active != 0`, `kind`: `0=Shock, 1=Cryo, 2=Flame`, `pan_milli` in `[-1000, 1000]`).
#[no_mangle]
pub extern "C" fn audio_set_beam(active: u32, kind: u32, pan_milli: i32) {
    let pan = (pan_milli as f32) * 0.001;
    with_state(|state| {
        let engine = ensure_engine(state);
        engine.set_beam_audio(active != 0, kind, pan);
    });
}

/// Trigger a spatialized procedural SFX (`gain_milli`, `pan_milli`, `pitch_milli` in thousandths).
#[no_mangle]
pub extern "C" fn audio_trigger(sfx_id: u32, gain_milli: u32, pan_milli: i32, pitch_milli: u32) {
    let gain = (gain_milli as f32) * 0.001;
    let pan = (pan_milli as f32) * 0.001;
    let pitch = if pitch_milli == 0 {
        1.0
    } else {
        (pitch_milli as f32) * 0.001
    };
    with_state(|state| {
        let engine = ensure_engine(state);
        engine.trigger_sfx_id(sfx_id, gain, pan, pitch);
    });
}

/// Silence active SFX voices and beams cleanly (e.g. on iOS AudioContext resume)
/// without losing BGM mode or toggle state.
#[no_mangle]
pub extern "C" fn audio_reset() {
    with_state(|state| {
        if let Some(engine) = state.engine.as_mut() {
            engine.reset_sfx();
        }
        state.out_buf.fill(0.0);
    });
}

/// Render up to 256 interleaved stereo `[L0, R0, ...]` frames into static WASM linear memory
/// and return a pointer to the buffer. Zero allocations.
#[no_mangle]
pub extern "C" fn audio_render_stereo(frames: u32) -> *const f32 {
    let clamped = (frames as usize).min(MAX_FRAMES);
    with_state(|state| {
        let engine = state.engine.get_or_insert_with(|| AudioEngine::new(48000.0));
        engine.render_stereo(&mut state.out_buf[..clamped * 2]);
        state.out_buf.as_ptr()
    })
}
