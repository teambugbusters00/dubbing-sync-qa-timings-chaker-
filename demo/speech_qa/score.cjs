"use strict";
const fs = require("node:fs");
const path = require("node:path");
const {analyze} = require("../../web/timing.js");
const dir = process.argv[2] || "speech-fixture";
const read = filename => fs.readFileSync(path.join(dir, filename));
const labels = JSON.parse(read("labels.json"));
const wav = read("fixture.wav");
const baseline = analyze(
  read("fixture.srt").toString(), wav.buffer.slice(wav.byteOffset, wav.byteOffset + wav.length),
  labels.tolerance_ms);
const modes = {baseline};
for (const filename of process.argv.slice(3)) {
  const report = JSON.parse(fs.readFileSync(filename, "utf8"));
  if (!/^silero_vad_(legacy|v5)$/.test(report.detection_mode)) throw Error("Expected an AI Speech report.");
  modes[report.detection_mode] = report;
}
const equal = (a, b) => JSON.stringify([...a].sort()) === JSON.stringify([...b].sort());
for (const [mode, report] of Object.entries(modes)) {
  if (report.tolerance_ms !== labels.tolerance_ms || report.cues.length !== labels.flags_by_cue.length) {
    throw Error("Compare reports for the same fixture and tolerance.");
  }
  console.log(JSON.stringify({
    mode,
    interference: labels.interference,
    exact_cues: report.cues.filter((cue, i) => equal(cue.flags, labels.flags_by_cue[i])).length,
    total_cues: report.cues.length,
    false_assigned_activity_on_nonspeech_cue: !!report.cues[2].observed_ms,
    unassigned_activity_ms: report.unassigned_activity_ms,
    per_cue: report.cues.map(c => ({cue: c.cue, observed_ms: c.observed_ms, flags: c.flags})),
  }, null, 2));
}
