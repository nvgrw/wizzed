// Dedicated-thread Stereo WASM AudioWorkletProcessor for WIZZED.
// Runs standalone zero-wasm-bindgen `wizzed_audio_worklet.wasm` directly on the
// audio rendering thread (~3ms latency, zero SharedArrayBuffer, zero GC per quantum).

const MAX_WASM_FRAMES = 256;

class WizzedAudioProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.exports = null;
    this.memBuf = null;
    this.memF32 = null;
    this.pendingCmds = [];
    this.bgmOn = 1;
    this.sfxOn = 1;

    this.port.onmessage = (ev) => {
      const msg = ev.data;
      if (!msg) return;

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
      } else if (kind === 4 && exp.audio_set_biome) {
        exp.audio_set_biome(a >>> 0, b >>> 0);
      }
    }
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    const outL = out && out[0];
    if (!outL) return true;
    const outR = out[1] || null;
    const totalFrames = outL.length;

    const exp = this.exports;
    if (!exp) {
      outL.fill(0);
      if (outR) outR.fill(0);
      return true;
    }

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
          outL[offset + i] = f32[base + i * 2];
          outR[offset + i] = f32[base + i * 2 + 1];
        }
      } else {
        for (let i = 0; i < n; i++) {
          outL[offset + i] = 0.5 * (f32[base + i * 2] + f32[base + i * 2 + 1]);
        }
      }
      offset += n;
    }
    return true;
  }
}

registerProcessor("wizzed-audio-processor", WizzedAudioProcessor);
