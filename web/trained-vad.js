"use strict";
(() => {
  const SAMPLE_RATE = 16000;
  const FRAME_SIZE = 512;
  const FRAME_MS = FRAME_SIZE * 1000 / SAMPLE_RATE;
  const FORMAT = "dub-sync-trained-vad-v1";
  const BANDS = [0, 250, 500, 1000, 2000, 3000, 4000, 6000, 8000];
  const FEATURE_NAMES = Object.freeze([
    "log_rms", "peak", "zero_crossing", "log_crest", "spectral_centroid",
    ...BANDS.slice(1).map((stop, i) => "band_" + BANDS[i] + "_" + stop), "spectral_flatness",
  ]);
  const window = Float64Array.from({length: FRAME_SIZE}, (_, i) =>
    0.5 - 0.5 * Math.cos(2 * Math.PI * i / (FRAME_SIZE - 1)));
  const reverse = Uint16Array.from({length: FRAME_SIZE}, (_, i) => {
    let out = 0;
    for (let bit = 1; bit < FRAME_SIZE; bit *= 2) { out = (out << 1) | (i & 1); i >>= 1; }
    return out;
  });
  const reTwiddle = Float64Array.from({length: FRAME_SIZE / 2}, (_, i) => Math.cos(-2 * Math.PI * i / FRAME_SIZE));
  const imTwiddle = Float64Array.from({length: FRAME_SIZE / 2}, (_, i) => Math.sin(-2 * Math.PI * i / FRAME_SIZE));
  const bandIndex = Uint8Array.from({length: FRAME_SIZE / 2 + 1}, (_, i) => {
    const hz = i * SAMPLE_RATE / FRAME_SIZE;
    const next = BANDS.findIndex(stop => stop > hz);
    return next < 0 ? BANDS.length - 2 : Math.max(0, next - 1);
  });

  // 32 ms, non-overlapping, zero-padded PCM frames. Node and browser use this same code.
  function extractFrame(samples, offset = 0) {
    let sum = 0, squares = 0, peak = 0, crossings = 0, previous = 0;
    for (let i = 0; i < FRAME_SIZE; i++) {
      const x = samples[offset + i] ?? 0;
      sum += x; squares += x*x; peak = Math.max(peak, Math.abs(x));
      if (i && (x >= 0) !== (previous >= 0)) crossings++;
      previous = x;
    }
    const mean = sum / FRAME_SIZE;
    const real = new Float64Array(FRAME_SIZE), imaginary = new Float64Array(FRAME_SIZE);
    for (let i = 0; i < FRAME_SIZE; i++) real[reverse[i]] = ((samples[offset + i] ?? 0) - mean) * window[i];
    for (let size = 2; size <= FRAME_SIZE; size *= 2) {
      const half = size / 2, stride = FRAME_SIZE / size;
      for (let start = 0; start < FRAME_SIZE; start += size) {
        for (let j = 0; j < half; j++) {
          const a = start + j, b = a + half, k = j * stride;
          const x = real[b] * reTwiddle[k] - imaginary[b] * imTwiddle[k];
          const y = real[b] * imTwiddle[k] + imaginary[b] * reTwiddle[k];
          real[b] = real[a] - x; imaginary[b] = imaginary[a] - y;
          real[a] += x; imaginary[a] += y;
        }
      }
    }
    const bins = FRAME_SIZE / 2;
    const bands = new Float64Array(BANDS.length - 1);
    let powerSum = 0, centroid = 0, logPowerSum = 0;
    for (let i = 1; i <= bins; i++) {
      const power = real[i]**2 + imaginary[i]**2;
      powerSum += power; centroid += i*power;
      logPowerSum += Math.log(Math.max(power, 1e-20));
      bands[bandIndex[i]] += power;
    }
    const rms = Math.sqrt(squares / FRAME_SIZE);
    return [
      Math.log10(Math.max(1e-8, rms)), peak, crossings / (FRAME_SIZE - 1),
      Math.log1p(peak / Math.max(1e-8, rms)),
      powerSum ? centroid / (bins * powerSum) : 0,
      ...bands.map(power => powerSum ? power / powerSum : 0),
      powerSum > 1e-16 ? Math.min(1, Math.exp(logPowerSum / bins) / (powerSum / bins)) : 0,
    ];
  }

  function validateModel(model) {
    const validArray = array => Array.isArray(array) && array.length === FEATURE_NAMES.length
      && array.every(Number.isFinite);
    if (!model || model.format !== FORMAT || model.sample_rate !== SAMPLE_RATE || model.frame_size !== FRAME_SIZE
      || !Array.isArray(model.feature_names) || model.feature_names.length !== FEATURE_NAMES.length
      || !FEATURE_NAMES.every((name, i) => model.feature_names[i] === name)
      || ![model.mean, model.scale, model.weights].every(validArray)
      || !model.scale.every(x => x > 0) || !Number.isFinite(model.bias)
      || !(model.threshold > 0 && model.threshold < 1)) throw Error("Invalid or incompatible trained model.");
    return model;
  }

  function predictFrame(features, model) {
    // Do not classify digital silence or near-zero codec residue as speech.
    if (features[0] < -5) return 0;
    let logit = model.bias;
    for (let i = 0; i < FEATURE_NAMES.length; i++) {
      logit += model.weights[i] * ((features[i] - model.mean[i]) / model.scale[i]);
    }
    return logit < 0 ? Math.exp(logit) / (1 + Math.exp(logit)) : 1 / (1 + Math.exp(-logit));
  }

  function spansFromProbabilities(probabilities, threshold, durationMs = probabilities.length * FRAME_MS) {
    const spans = [];
    const continuing = Math.max(0.05, threshold - 0.15);
    let start = -1, end = -1, strong = 0, quiet = 0;
    const close = () => {
      if (strong >= 4 && start * FRAME_MS < durationMs) {
        spans.push([start * FRAME_MS, Math.min((end + 1) * FRAME_MS, durationMs)]);
      }
      start = end = -1; strong = quiet = 0;
    };
    for (let i = 0; i < probabilities.length; i++) {
      const p = probabilities[i];
      if (p >= threshold) {
        if (start < 0) start = i;
        end = i; strong++; quiet = 0;
      } else if (start >= 0) {
        if (p >= continuing) { end = i; quiet = 0; }
        else if (++quiet >= 3) close();
      }
    }
    if (start >= 0) close();
    return spans;
  }

  function speechSpans(samples, model) {
    validateModel(model);
    const probabilities = [];
    for (let offset = 0; offset < samples.length; offset += FRAME_SIZE) {
      probabilities.push(predictFrame(extractFrame(samples, offset), model));
    }
    return spansFromProbabilities(probabilities, model.threshold, Math.round(samples.length * 1000 / SAMPLE_RATE));
  }

  let modelRequest;
  async function loadModel() {
    if (!modelRequest) {
      modelRequest = (async () => {
        const response = await fetch("models/tamil-vad.json", {signal: AbortSignal.timeout(15000)});
        if (!response.ok) throw Error("No trained model is published.");
        return validateModel(await response.json());
      })().catch(error => {
        modelRequest = undefined;
        throw error;
      });
    }
    return modelRequest;
  }

  async function analyze(srt, wav, tolerance = 180) {
    const qa = globalThis.DubSyncQA;
    const audio = qa.readWav(wav);
    if (audio.duration > 180000) throw Error("The Tamil-trained mode accepts clips up to 3 minutes. Use Energy baseline for longer clips.");
    const energy = qa.analyze(srt, wav, tolerance);
    let model;
    try { model = await loadModel(); }
    catch {
      throw Error("The Tamil-trained model is unavailable. Choose Silero or Energy baseline; no fallback report was generated.");
    }
    const spans = speechSpans(qa.resample16k(audio), model);
    const report = qa.review(qa.parseSrt(srt), spans, audio.duration, tolerance);
    delete report.activity_floor_dbfs;
    return {
      ...report,
      detection_mode: "tamil_trained_vad",
      model_format: model.format,
      model_frame_ms: FRAME_MS,
      model_threshold: model.threshold,
      comparison: {energy},
    };
  }

  const api = {
    FORMAT, SAMPLE_RATE, FRAME_SIZE, FEATURE_NAMES, extractFrame, validateModel, predictFrame,
    spansFromProbabilities, speechSpans, analyze,
  };
  if (typeof module === "undefined") globalThis.DubSyncTrained = api;
  else module.exports = api;
})();
