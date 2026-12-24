// Minimal AudioWorkletProcessor for GAEM's pure-Rust procedural audio engine.
// Pulls pre-rendered PCM chunks from a 3-buffer zero-GC transferable pool so
// iOS Safari never suffers ScriptProcessorNode main-thread audio stalls.

class GaemPcmProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.offset = 0;
    this.port.onmessage = (ev) => {
      const chunk = ev.data;
      if (chunk instanceof Float32Array && chunk.length > 0) {
        this.queue.push(chunk);
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0] && outputs[0][0];
    if (!out) return true;

    let written = 0;
    const needed = out.length;

    while (written < needed && this.queue.length > 0) {
      const cur = this.queue[0];
      const avail = cur.length - this.offset;
      const take = Math.min(avail, needed - written);
      out.set(cur.subarray(this.offset, this.offset + take), written);
      written += take;
      this.offset += take;

      if (this.offset >= cur.length) {
        const done = this.queue.shift();
        this.offset = 0;
        this.port.postMessage(done, [done.buffer]);
      }
    }

    if (written < needed) {
      out.fill(0, written);
    }
    return true;
  }
}

registerProcessor("gaem-pcm-processor", GaemPcmProcessor);
