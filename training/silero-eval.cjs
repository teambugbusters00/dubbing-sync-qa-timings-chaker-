"use strict";
const fs = require("node:fs");
const path = require("node:path");
const qa = require("../web/timing.js");
const {SAMPLE_RATE} = require("../web/trained-vad.js");
function wav(pcm) {
  const bytes = Buffer.alloc(44+pcm.length);
  bytes.write("RIFF",0); bytes.writeUInt32LE(36+pcm.length,4); bytes.write("WAVEfmt ",8);
  bytes.writeUInt32LE(16,16); bytes.writeUInt16LE(1,20); bytes.writeUInt16LE(1,22);
  bytes.writeUInt32LE(SAMPLE_RATE,24); bytes.writeUInt32LE(SAMPLE_RATE*2,28);
  bytes.writeUInt16LE(2,32); bytes.writeUInt16LE(16,34); bytes.write("data",36);
  bytes.writeUInt32LE(pcm.length,40); pcm.copy(bytes,44);
  return bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length);
}
async function evaluate(clips) {
  const modelDir=path.dirname(require.resolve("@ricky0123/vad-web"));
  globalThis.ort=require("onnxruntime-web");
  globalThis.DubSyncQA=qa;
  const previousFetch=globalThis.fetch;
  globalThis.fetch=async url=>{
    if (!String(url).endsWith("@ricky0123/vad-web@0.0.31/dist/silero_vad_v5.onnx")) throw Error("Unexpected model asset");
    const w=fs.readFileSync(path.join(modelDir,"silero_vad_v5.onnx"));
    return new Response(w);
  };
  try {
    require("../web/speech.js");
    const predicted=[];
    for(const clip of clips) {
      const report=await globalThis.DubSyncSpeech.analyze("1\n00:00:00,000 --> 00:00:01,000\nEvaluation cue\n",wav(clip.bytes),250);
      predicted.push(Boolean(report.cues[0].observed_ms));
    }
    return predicted;
  } finally {globalThis.fetch=previousFetch;}
}
module.exports={evaluate,wav};
