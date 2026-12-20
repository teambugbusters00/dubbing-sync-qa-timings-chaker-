"use strict";
(() => {
  const runtime = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
  const weights = "https://cdn.jsdelivr.net/npm/@ricky0123/vad-web@0.0.31/dist/silero_vad_v5.onnx";
  const modelRate = 16000;
  const frameSize = 512;
  const contextSize = 64;
  const frameMs = 32;
  let runtimeReady;

  async function loadRuntime() {
    if (globalThis.ort) return globalThis.ort;
    if (!runtimeReady) {
      runtimeReady = new Promise((resolve, reject) => {
        const script = document.createElement("script");
        script.src = runtime + "ort.wasm.min.js";
        script.crossOrigin = "anonymous";
        script.referrerPolicy = "no-referrer";
        const fail = () => {
          clearTimeout(timer);
          script.remove();
          reject(Error("The model runtime download failed."));
        };
        const timer = setTimeout(fail, 15000);
        script.onload = () => {
          clearTimeout(timer);
          if (globalThis.ort) resolve(globalThis.ort);
          else fail();
        };
        script.onerror = fail;
        document.head.append(script);
      }).catch(error => { runtimeReady = undefined; throw error; });
    }
    return runtimeReady;
  }

  function resample({view, offset, count, rate}) {
    const at = i => view.getInt16(offset + 2 * i, true) / 32768;
    const ratio = rate / modelRate;
    const samples = new Float32Array(Math.floor(count / ratio));
    for (let i = 0; i < samples.length; i++) {
      const from = i * ratio;
      const lo = Math.floor(from);
      if (ratio <= 1) {
        const frac = from - lo;
        samples[i] = at(lo) * (1-frac) + at(Math.min(lo+1, count-1)) * frac;
      } else {
        const to = Math.min(count, (i+1) * ratio);
        let sum = 0;
        for (let j = lo; j < Math.ceil(to); j++) {
          const overlap = Math.max(0, Math.min(j+1,to) - Math.max(j,from));
          sum += at(j) * overlap;
        }
        samples[i] = sum / (to - from);
      }
    }
    return samples;
  }

  // Silero v5 consumes 512 samples plus the preceding 64 as context.
  // Carry its recurrent state across frames within a clip, never between clips.
  async function detectSpeech(ort, model, samples, duration) {
    if (!samples.length) return [];
    const session = await ort.InferenceSession.create(model, {executionProviders:["wasm"]});
    let state = new ort.Tensor("float32", new Float32Array(256), [2,1,128]);
    const sr = new ort.Tensor("int64", BigInt64Array.of(16000n), []);
    const window = new Float32Array(contextSize + frameSize);
    const spans = [];
    let start = null, last = null, speechFrames = 0, silence = 0;
    const finish = () => {
      if (speechFrames >= 6) spans.push([start*frameMs, Math.min(duration, (last+1)*frameMs)]);
      start = last = null;
      silence = speechFrames = 0;
    };

    try {
      for (let i = 0, frame = 0; i < samples.length; i += frameSize, frame++) {
        window.copyWithin(0, frameSize);
        window.fill(0, contextSize);
        window.set(samples.subarray(i, i+frameSize), contextSize);
        const input = new ort.Tensor("float32", window, [1, window.length]);
        let output;
        try { output = await session.run({input,state,sr}); }
        finally { input.dispose(); }
        state.dispose();
        state = output.stateN;
        const p = output.output.data[0];
        output.output.dispose();
        if (p >= 0.5) {
          if (start === null) start = frame;
          last = frame;
          speechFrames++;
          silence = 0;
        } else if (start !== null) {
          if (p >= 0.35) { last = frame; silence = 0; }
          else if (++silence >= 3) finish();
        }
      }
      if (start !== null) finish();
      return spans;
    } finally {
      state.dispose();
      sr.dispose();
      await session.release();
    }
  }

  async function analyze(srt, wav, tolerance = 180) {
    const qa = globalThis.DubSyncQA;
    const audio = qa.readWav(wav);
    if (audio.duration > 180000) throw Error("AI mode accepts clips up to 3 minutes. For longer clips use Energy baseline.");
    const energy = qa.analyze(srt, wav, tolerance);
    let spans;
    try {
      const ort = await loadRuntime();
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      ort.env.wasm.initTimeout = 15000;
      if (typeof document !== "undefined") ort.env.wasm.wasmPaths = runtime;
      const response = await fetch(weights, {
        referrerPolicy:"no-referrer", credentials:"omit", signal:AbortSignal.timeout(15000),
      });
      if (!response.ok) throw Error("The speech model download failed.");
      spans = await detectSpeech(ort, await response.arrayBuffer(), resample(audio), audio.duration);
    } catch (error) {
      console.warn("Speech model unavailable:", error);
      throw Error("AI speech detection could not run. Retry with an internet connection or choose Energy baseline.");
    }
    const report = qa.review(qa.parseSrt(srt), spans, audio.duration, tolerance);
    delete report.activity_floor_dbfs;
    return {
      ...report,
      detection_mode:"silero_vad_v5",
      model_artifact:"@ricky0123/vad-web@0.0.31/dist/silero_vad_v5.onnx",
      model_frame_ms:frameMs,
      comparison:{energy},
    };
  }

  globalThis.DubSyncSpeech = {analyze};
})();
