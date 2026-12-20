"use strict";
const fs = require("node:fs");
const path = require("node:path");
const {
  FRAME_SIZE, SAMPLE_RATE, FEATURE_NAMES, extractFrame, predictFrame, spansFromProbabilities,
} = require("../web/trained-vad.js");

const input = process.argv[2] || "training-data";
const output = process.argv[3] || "training-output";
const d = FEATURE_NAMES.length;
const {wav} = require("./silero-eval.cjs");
const qa = require("../web/timing.js");
const learn = {seed: 5147, epochs: 55, batch: 128, rate: 0.035, l2: 0.001};
let seed = learn.seed;
function random() {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return seed / 4294967296;
}
const sigmoid = x => 1 / (1 + Math.exp(-Math.max(-40, Math.min(40, x))));
function shuffle(items) {
  for (let i=items.length-1; i>0; i--) {
    const j = Math.floor(random() * (i+1));
    [items[i],items[j]] = [items[j],items[i]];
  }
  return items;
}
function load(split) {
  const ids = new Set();
  const clips = fs.readFileSync(path.join(input,split+".jsonl"),"utf8").trim().split("\n").map((line,i) => {
    const {pcm,label,source,id} = JSON.parse(line);
    if (![0,1].includes(label) || typeof id!=="string" || ids.has(id) || typeof source!=="string")
      throw Error(`Bad or duplicate row ${split}:${i+1}`);
    ids.add(id);
    const bytes = Buffer.from(pcm,"base64");
    if (!bytes.length || bytes.length%2 || bytes.length > SAMPLE_RATE*2)
      throw Error(`Unsupported PCM length ${split}:${i+1}`);
    const samples = Float32Array.from({length:bytes.length/2},(_,j)=>bytes.readInt16LE(j*2)/32768);
    const frames = Array.from({length:Math.ceil(samples.length/FRAME_SIZE)},(_,j)=>extractFrame(samples,j*FRAME_SIZE));
    return {label,source,id,bytes,frames,duration:samples.length*1000/SAMPLE_RATE};
  });
  if (clips.filter(c=>c.label).length<10 || clips.filter(c=>!c.label).length<10)
    throw Error(`Need at least ten examples of each class in ${split}.`);
  return clips;
}
function train(trainClips) {
  // Dataset labels are clip-level. Keep the energetic core of word clips as
  // weak positive labels; do not call these human-labeled speech boundaries.
  const rows = trainClips.flatMap(clip => {
    const peak = Math.max(...clip.frames.map(f=>f[0]));
    const selected = clip.label ? clip.frames.filter(f=>f[0]>=peak-1.2) : clip.frames;
    return selected.map(x=>({x,y:clip.label}));
  });
  const positive = rows.filter(r=>r.y===1), negative = rows.filter(r=>r.y===0);
  const balanced = [...positive, ...shuffle(negative).slice(0,positive.length)];
  const mean = Array(d).fill(0), scale = Array(d).fill(0), weights = Array(d).fill(0);
  for (const {x} of balanced) for(let j=0;j<d;j++) mean[j]+=x[j]/balanced.length;
  for (const {x} of balanced) for(let j=0;j<d;j++) scale[j]+=(x[j]-mean[j])**2/balanced.length;
  for(let j=0;j<d;j++) scale[j]=Math.max(1e-4,Math.sqrt(scale[j]));
  const normalized = balanced.map(({x,y})=>({x:x.map((v,j)=>(v-mean[j])/scale[j]),y}));
  let bias=0;
  for(let epoch=0;epoch<learn.epochs;epoch++) {
    shuffle(normalized);
    for(let i=0;i<normalized.length;i+=learn.batch) {
      const g=Array(d).fill(0);
      let gb=0, count=0;
      for(let k=i;k<Math.min(i+learn.batch,normalized.length);k++) {
        const {x,y}=normalized[k];
        const e=sigmoid(x.reduce((z,v,j)=>z+v*weights[j],bias))-y;
        for(let j=0;j<d;j++) g[j]+=e*x[j];
        gb+=e; count++;
      }
      const rate=learn.rate/(1+epoch/40);
      for(let j=0;j<d;j++) weights[j]-=rate*(g[j]/count+learn.l2*weights[j]);
      bias-=rate*gb/count;
    }
  }
  return {format:"dub-sync-trained-vad-v1", sample_rate:SAMPLE_RATE, frame_size:FRAME_SIZE,
          feature_names:[...FEATURE_NAMES],mean,scale,weights,bias,threshold:0.5};
}
function confusion(labels,predictions) {
  let tp=0,tn=0,fp=0,fn=0;
  labels.forEach((label,i)=>{if(label) predictions[i] ? tp++ : fn++; else predictions[i] ? fp++ : tn++;});
  return {tp,tn,fp,fn,precision:tp/Math.max(1,tp+fp),recall:tp/Math.max(1,tp+fn),f1:2*tp/Math.max(1,2*tp+fp+fn),false_positive_rate:fp/Math.max(1,fp+tn)};
}
const labels=clips=>clips.map(c=>c.label);
function predictClip(clips, probabilities, threshold) {
  return clips.map((clip,i)=>spansFromProbabilities(probabilities[i],threshold,clip.duration).length>0);
}
const probs=(clips,model)=>clips.map(c=>c.frames.map(f=>predictFrame(f,model)));
function benchmarkEnergy(test) {
  return confusion(labels(test),test.map(c=>qa.detectWav(wav(c.bytes)).spans.length>0));
}
function summarize(clips) {
  return {total:clips.length,speech:labels(clips).filter(Boolean).length,
    sources:Object.fromEntries([...new Set(clips.map(c=>c.source))].sort().map(s=>[s,clips.filter(c=>c.source===s).length]))};
}
async function main() {
  const trainClips=load("train"), dev=load("validation"), test=load("test");
  const allIds = [...trainClips,...dev,...test].map(c=>c.source+":"+c.id);
  if (new Set(allIds).size!==allIds.length) throw Error("Clip ID crosses splits.");
  const model=train(trainClips), validation=probs(dev,model);
  const ranked=Array.from({length:17},(_,i)=>(i+2)/20).map(threshold=>{
    const val=confusion(labels(dev),predictClip(dev,validation,threshold));
    return {threshold:Number(threshold.toFixed(2)),val};
  }).sort((a,b)=>b.val.f1-a.val.f1 || a.val.fp-b.val.fp || Math.abs(a.threshold-.5)-Math.abs(b.threshold-.5));
  model.threshold=ranked[0].threshold;
  const trainSources=[...new Set(trainClips.filter(c=>c.label).map(c=>c.source))].sort();
  model.metadata={name:trainSources.some(x=>x.includes("fleurs"))?"Multilingual speech pilot":"Tamil speech pilot",
    speech_sources:trainSources,training_commit:process.env.GITHUB_SHA||null,
    workflow_run:process.env.GITHUB_RUN_ID||null,training_examples:trainClips.length};
  const trainedPredictions=predictClip(test,probs(test,model),model.threshold);
  const trained=confusion(labels(test),trainedPredictions);
  const metrics={task:"clip-level speech presence on held-out clips; not boundary accuracy",seed:learn.seed,
    training_commit:model.metadata.training_commit,workflow_run:model.metadata.workflow_run,
    datasets:fs.existsSync(path.join(input,"dataset_manifest.json")) ? JSON.parse(fs.readFileSync(path.join(input,"dataset_manifest.json"),"utf8")) : null,
    split:{train:summarize(trainClips),dev:summarize(dev),test:summarize(test)},
    validation:{threshold:model.threshold,...ranked[0].val},test:{trained,energy:benchmarkEnergy(test)}};
  const sileroPredictions=process.argv.includes("--silero")?await require("./silero-eval.cjs").evaluate(test):null;
  if(sileroPredictions) metrics.test.silero=confusion(labels(test),sileroPredictions);
  metrics.test_by_source=Object.fromEntries(Object.keys(summarize(test).sources).map(source=>{
    const indexes=test.flatMap((c,i)=>c.source===source?[i]:[]);
    const actual=indexes.map(i=>test[i].label);
    const summarizeSource=pred=>({label:actual[0],detected:indexes.filter(i=>pred[i]).length,total:indexes.length});
    return [source,{trained:summarizeSource(trainedPredictions),...(sileroPredictions?{silero:summarizeSource(sileroPredictions)}:{})}];
  }));
  fs.mkdirSync(output,{recursive:true});
  fs.writeFileSync(path.join(output,"tamil-vad.json"),JSON.stringify(model,null,2)+"\n");
  fs.writeFileSync(path.join(output,"metrics.json"),JSON.stringify(metrics,null,2)+"\n");
  console.log(JSON.stringify(metrics,null,2));
  // Small public model only; never include speech clips or speaker identifiers.
  if (process.env.GITHUB_ACTIONS==="true") {
    console.log("MODEL_JSON_BASE64="+Buffer.from(JSON.stringify(model)).toString("base64"));
    console.log("METRICS_JSON_BASE64="+Buffer.from(JSON.stringify(metrics)).toString("base64"));
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
