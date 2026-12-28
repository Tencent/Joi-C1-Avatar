class AvatarMic extends AudioWorkletProcessor {
  constructor() {
    super();
    this.phase = this.sum = this.index = 0;
    this.block = new ArrayBuffer(1024);
    this.view = new DataView(this.block);
  }
  process(inputs) {
    const samples = inputs[0]?.[0];
    if (!samples) return true;
    const ratio = 16000 / sampleRate;
    for (const sample of samples) {
      let left = ratio;
      while (left > 1e-8) {
        const part = Math.min(left, 1 - this.phase);
        this.phase += part;
        this.sum += sample * part;
        left -= part;
        if (this.phase >= 1 - 1e-8) {
          const x = Math.max(-1, Math.min(1, this.sum));
          this.view.setInt16(this.index++ * 2, x < 0 ? Math.round(x * 32768) : Math.round(x * 32767), true);
          this.phase = this.sum = 0;
          if (this.index === 512) {
            this.port.postMessage(this.block, [this.block]);
            this.block = new ArrayBuffer(1024);
            this.view = new DataView(this.block);
            this.index = 0;
          }
        }
      }
    }
    return true;
  }
}
registerProcessor('avatar-mic', AvatarMic);
