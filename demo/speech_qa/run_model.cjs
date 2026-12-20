"use strict";
// Local benchmark only; the web app uses the same model and settings.
const fs = require("node:fs");
const path = require("node:path");
const qa = require("../../web/timing.js");
const resolved = require.resolve("@ricky0123/vad-web");
const { NonRealTimeVAD } = require(resolved);
const ort = require("onnxruntime-web");
const vm = require("node:vm");
const dir = process.argv[2] || "speech-fixture";
const read = name => fs.readFileSync(path.join(dir, name));
const arrayBuffer = bytes => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length);

async function runLegacy() {
  const model = fs.readFileSync(path.join(path.dirname(resolved), "silero_vad_legacy.onnx"));
  const {view, offset, count, rate, duration} = qa.readWav(arrayBuffer(read("fixture.wav")));
  const samples = Float32Array.from({length: count}, (_, i) => view.getInt16(offset + 2*i, true) / 32768);
  const detector = await NonRealTimeVAD.new({
    modelFetcher: () => arrayBuffer(model),
    ortConfig(ort) { ort.env.wasm.numThreads = 1; ort.env.wasm.proxy = false; },
    positiveSpeechThreshold: 0.5, negativeSpeechThreshold: 0.35,
    redemptionMs: 96, preSpeechPadMs: 0, minSpeechMs: 192,
  });
  const spans = [];
  for await (const {start, end} of detector.run(samples, rate)) {
    const lo = Math.max(0, Math.round(start));
    const hi = Math.min(duration, Math.round(end));
    if (hi > lo) spans.push([lo, hi]);
  }
  const {tolerance_ms} = JSON.parse(read("labels.json"));
  const report = qa.review(qa.parseSrt(read("fixture.srt").toString()), spans, duration, tolerance_ms);
  delete report.activity_floor_dbfs;
  report.detection_mode = "silero_vad_legacy";
  fs.writeFileSync(path.join(dir, "silero-legacy-report.json"), JSON.stringify(report, null, 2) + "\n");
}
async function runWebModel() {
  // Use the shipped implementation. The only substitutions are infrastructure:
  // Node's copy of the same ORT build and the same pre-trained model from npm.
  Object.defineProperty(ort.env.wasm, "wasmPaths", {
    configurable: true,
    get: () => undefined,
    set: () => {},
  });
  const context = vm.createContext({
    ArrayBuffer, DataView, Float32Array, Int32Array, BigInt64Array, Uint8Array,
    ort, DubSyncQA: qa, AbortSignal, URL, console,
    async fetch(url) {
      const file = String(url).split("/").at(-1);
      if (file !== "silero_vad_v5.onnx" && file !== "silero_vad_legacy.onnx") {
        throw Error("Benchmark expected a pinned local Silero model asset.");
      }
      const weights = fs.readFileSync(path.join(path.dirname(resolved), file));
      return {ok: true, arrayBuffer: async () => arrayBuffer(weights)};
    },
  });
  const app = path.join(__dirname, "../../web/speech.js");
  vm.runInContext(fs.readFileSync(app, "utf8"), context, {filename: app});
  const {tolerance_ms} = JSON.parse(read("labels.json"));
  const report = await context.DubSyncSpeech.analyze(
    read("fixture.srt").toString(), arrayBuffer(read("fixture.wav")), tolerance_ms,
  );
  fs.writeFileSync(path.join(dir, "silero-report.json"), JSON.stringify(report, null, 2) + "\n");
}

(process.argv[3] === "--legacy" ? runLegacy() : runWebModel()).catch(error => {
  console.error(error);
  process.exitCode = 1;
});
