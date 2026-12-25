// Dedicated-thread Stereo WASM AudioWorkletProcessor for GAEM.
// Runs standalone zero-wasm-bindgen `gaem_audio_worklet.wasm` directly on the
// audio rendering thread (~3ms latency, zero SharedArrayBuffer, zero GC per
// quantum), with a smooth 32-sample fade-out PCM fallback if ever fed raw chunks.

const MAX_WASM_FRAMES = 256;
const FADE_SAMPLES = 32;

class GaemAudioProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.exports = null;
    this.memBuf = null;
    this.memF32 = null;
    this.pendingCmds = [];
    this.bgmOn = 1;
    this.sfxOn = 1;

    // Graceful fallback PCM queue (used only if WASM module fails to load)
    this.pcmQueue = [];
    this.pcmOffset = 0;
    this.lastL = 0.0;
    this.lastR = 0.0;
    this.fadeRemaining = 0;

    this.port.onmessage = (ev) => {
      const msg = ev.data;
      if (!msg) return;

      if (msg instanceof Float32Array && msg.length > 0) {
        this.pcmQueue.push(msg);
        return;
      }

      if (msg.type === "init" && msg.module) {
        this.bgmOn = msg.bgmOn ? 1 : 0;
        this.sfxOn = msg.sfxOn ? 1 : 0;
        const sr = (msg.sampleRate || sampleRate || 48000) >>> 0;
        WebAssembly.instantiate(msg.module, {})
          .then((instance) => {
            const exp = instance.exports;
            this.exports = exp;
            this.memBuf = null;
            this.memF32 = null;
            if (exp.audio_init) exp.audio_init(sr);
            if (exp.audio_set_gains) exp.audio_set_gains(this.bgmOn, this.sfxOn);
            for (let i = 0; i < this.pendingCmds.length; i++) {
              this._applyCmds(this.pendingCmds[i]);
            }
            this.pendingCmds.length = 0;
            this.port.postMessage({ type: "ready" });
          })
          .catch((err) => {
            this.port.postMessage({ type: "error", error: String(err) });
          });
      } else if (msg.type === "cmds" && msg.cmds) {
        if (this.exports) {
          this._applyCmds(msg.cmds);
        } else if (this.pendingCmds.length < 64) {
          this.pendingCmds.push(msg.cmds);
        }
      } else if (msg.type === "gains") {
        this.bgmOn = msg.bgmOn ? 1 : 0;
        this.sfxOn = msg.sfxOn ? 1 : 0;
        if (this.exports && this.exports.audio_set_gains) {
          this.exports.audio_set_gains(this.bgmOn, this.sfxOn);
        }
      } else if (msg.type === "reset") {
        this.pendingCmds.length = 0;
        if (this.exports && this.exports.audio_reset) {
          this.exports.audio_reset();
        }
      }
    };
  }

  _applyCmds(cmds) {
    const exp = this.exports;
    if (!exp) return;
    for (let i = 0; i + 4 < cmds.length; i += 5) {
      const kind = cmds[i];
      const a = cmds[i + 1];
      const b = cmds[i + 2];
      const c = cmds[i + 3];
      const d = cmds[i + 4];
      if (kind === 1) {
        exp.audio_trigger(a >>> 0, b >>> 0, c | 0, d >>> 0);
      } else if (kind === 2) {
        exp.audio_set_bgm(a >>> 0, b >>> 0);
      } else if (kind === 3) {
        exp.audio_set_beam(a >>> 0, b >>> 0, c | 0);
      }
    }
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    const outL = out && out[0];
    if (!outL) return true;
    const outR = out[1] || null;
    const totalFrames = outL.length;

    if (this.exports) {
      const exp = this.exports;
      let offset = 0;
      while (offset < totalFrames) {
        const n = Math.min(MAX_WASM_FRAMES, totalFrames - offset);
        const ptr = exp.audio_render_stereo(n) >>> 0;
        if (this.memBuf !== exp.memory.buffer) {
          this.memBuf = exp.memory.buffer;
          this.memF32 = new Float32Array(this.memBuf);
        }
        const f32 = this.memF32;
        const base = ptr >>> 2;
        if (outR) {
          for (let i = 0; i < n; i++) {
            const l = f32[base + i * 2];
            const r = f32[base + i * 2 + 1];
            outL[offset + i] = l;
            outR[offset + i] = r;
          }
          this.lastL = outL[offset + n - 1];
          this.lastR = outR[offset + n - 1];
        } else {
          for (let i = 0; i < n; i++) {
            const m = 0.5 * (f32[base + i * 2] + f32[base + i * 2 + 1]);
            outL[offset + i] = m;
          }
          this.lastL = outL[offset + n - 1];
          this.lastR = this.lastL;
        }
        offset += n;
      }
      return true;
    }

    // Fallback: drain main-thread PCM chunks if provided, with clickless 32-sample fade on underrun
    let written = 0;
    while (written < totalFrames && this.pcmQueue.length > 0) {
      const cur = this.pcmQueue[0];
      const avail = cur.length - this.pcmOffset;
      const take = Math.min(avail, totalFrames - written);
      const slice = cur.subarray(this.pcmOffset, this.pcmOffset + take);
      outL.set(slice, written);
      if (outR) outR.set(slice, written);
      this.lastL = slice[take - 1];
      this.lastR = this.lastL;
      this.fadeRemaining = FADE_SAMPLES;
      written += take;
      this.pcmOffset += take;

      if (this.pcmOffset >= cur.length) {
        const done = this.pcmQueue.shift();
        this.pcmOffset = 0;
        this.port.postMessage(done, [done.buffer]);
      }
    }

    if (written < totalFrames) {
      for (let i = written; i < totalFrames; i++) {
        if (this.fadeRemaining > 0) {
          const g = this.fadeRemaining / FADE_SAMPLES;
          outL[i] = this.lastL * g;
          if (outR) outR[i] = this.lastR * g;
          this.fadeRemaining -= 1;
        } else {
          outL[i] = 0.0;
          if (outR) outR[i] = 0.0;
        }
      }
    }

    return true;
  }
}

registerProcessor("gaem-audio-processor", GaemAudioProcessor);
