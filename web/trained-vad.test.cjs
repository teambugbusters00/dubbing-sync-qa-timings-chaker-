"use strict";
const assert = require("node:assert/strict");
const qa = require("./timing.js");
const vad = require("./trained-vad.js");

const blank = vad.extractFrame(new Float32Array(vad.FRAME_SIZE));
assert.equal(blank.length, vad.FEATURE_NAMES.length);
assert.equal(blank[0], -8);
assert(blank.slice(1).every(x => x === 0));

const tone = Float32Array.from({length: vad.FRAME_SIZE},
  (_, i) => 0.8 * Math.sin(2 * Math.PI * 625 * i / vad.SAMPLE_RATE));
const spectrum = vad.extractFrame(tone);
assert(spectrum[vad.FEATURE_NAMES.indexOf("band_500_1000")] > 0.99);
assert(Math.abs(spectrum[4] * 8000 - 625) < 10);
assert.deepEqual(vad.spansFromProbabilities([.8,.8,.2,.8,.8,.1,.1,.1], .5), [[0,160]]);
assert.deepEqual(vad.spansFromProbabilities([.8,.8,.8,.1,.1,.1], .5), []);
assert.deepEqual(vad.spansFromProbabilities([.8,.8,.8,.8], .5, 101), [[0,101]]);

// Fabricated weights test plumbing, not the performance of the fitted model.
const zero = Array(vad.FEATURE_NAMES.length).fill(0);
const toyModel = {
  format: vad.FORMAT, sample_rate: vad.SAMPLE_RATE, frame_size: vad.FRAME_SIZE,
  feature_names: vad.FEATURE_NAMES, mean: zero, scale: zero.map(() => 1),
  weights: zero.map((_, i) => i === 0 ? 10 : 0), bias: 36, threshold: 0.5,
};
assert.throws(() => vad.validateModel({...toyModel, scale: zero}), /Invalid/);
assert(vad.predictFrame(blank, toyModel) < 0.01);
assert(vad.predictFrame(spectrum, toyModel) > 0.99);

(async () => {
  globalThis.DubSyncQA = qa;
  const {srt,wav} = qa.sample();
  let requests = 0;
  globalThis.fetch = async url => {
    assert.equal(url, "models/tamil-vad.json");
    requests++;
    return requests === 1 ? new Response("", {status:404}) : Response.json(toyModel);
  };
  await assert.rejects(vad.analyze(srt,wav), /no fallback report/);
  const report = await vad.analyze(srt,wav);
  assert.equal(requests, 2);
  assert.equal(report.detection_mode, "tamil_trained_vad");
  assert.deepEqual(report.comparison.energy, qa.analyze(srt, wav));
  assert(report.cues.some(cue => cue.observed_ms));
  console.log("Trained VAD features, span grouping, schema validation, and fallback checks passed.");
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
