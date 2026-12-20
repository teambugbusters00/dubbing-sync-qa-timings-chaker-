"use strict";
const $=id=>document.getElementById(id);
const say=(s,bad=false)=>{$("status").textContent=s;$("status").className=bad?"error":"";};
const fmt=ms=>((ms??0)/1000).toFixed(2)+" s";
const range=pair=>pair?fmt(pair[0])+" – "+fmt(pair[1]):"None";
let report=null, audioURL=null;
function show(r,wav){
 report=r;$("rows").replaceChildren();
 const baseline=r.comparison?.energy;
 $("baseline-heading").hidden=!baseline;$("comparison").hidden=!baseline;
 if(baseline){const label=r.detection_mode==="tamil_trained_vad"?"Tamil-trained model":"Silero AI";const different=r.cues.filter((c,i)=>JSON.stringify(c.flags)!==JSON.stringify(baseline.cues[i].flags)).length;
 $("comparison").textContent=label+" flags "+r.review_cues+" cue(s); the energy baseline flags "+baseline.review_cues+". Their flags differ on "+different+" cue(s).";}
 $("summary").textContent=r.review_cues+" of "+r.cues.length+" cues need review";
 if(audioURL)URL.revokeObjectURL(audioURL);
 audioURL=URL.createObjectURL(new Blob([wav],{type:"audio/wav"}));$("player").src=audioURL;
 $("extra").textContent=r.unassigned_activity_ms.length?"Unassigned activity: "+r.unassigned_activity_ms.map(range).join(", "):"No unassigned activity.";
 for(const [i,cue] of r.cues.entries()){const tr=document.createElement("tr");
 const append=(message,cls)=>{const td=document.createElement("td");td.textContent=message;if(cls)td.className=cls;tr.append(td);};
 const seek=document.createElement("button");seek.className="secondary";seek.textContent="#"+cue.cue+" · "+range(cue.expected_ms);
 seek.onclick=()=>{const player=$("player");if(player.readyState===0){say("Audio is still loading. Try again.");return;}player.currentTime=Math.min(player.duration,cue.expected_ms[0]/1000);player.play().catch(()=>say("Use the audio controls to start playback."));};
 const td=document.createElement("td");td.append(seek);tr.append(td);
 append(cue.text);append(range(cue.observed_ms));append(cue.flags.length?cue.flags.map(x=>x.replace(/_/g," ")).join(", "):"On time",cue.flags.length?"flag":"clean"); if(baseline){const b=baseline.cues[i];append(b.flags.length?b.flags.map(x=>x.replace(/_/g," ")).join(", "):"On time",b.flags.length?"flag":"clean");}
 $("rows").append(tr);}
 $("result").hidden=false;
}
async function run(source,mode="files") {
 const selected=document.querySelector('input[name="mode"]:checked').value;
 const detector=mode==="tones"?"energy":mode==="speech-sample"&&selected==="energy"?"speech":selected;
 const caption=detector==="trained"?"Tamil-trained model":detector==="speech"?"Silero AI":"Energy baseline";
 say(detector==="energy"?"Analyzing…":"Loading "+caption+" and analyzing audio locally…");
 $("analyze").disabled=$("demo").disabled=$("speech-sample").disabled=true;$("result").hidden=true;report=null;
 try {
   await new Promise(r=>requestAnimationFrame(r));
   const data=await source();
   const tolerance=mode==="speech-sample"?250:Number($("tol").value);
   const api=detector==="trained"?DubSyncTrained:detector==="speech"?DubSyncSpeech:DubSyncQA;
   const r=await api.analyze(data.srt,data.wav,tolerance);
   show(r,data.wav);
   say(mode==="tones"?"Energy baseline sample loaded. These are synthetic tones, not speech.":
       mode==="speech-sample"?caption+" sample comparison complete (250 ms tolerance).":caption+" analysis complete.");
 }
 catch(e){say(e.message||"Could not analyze these inputs.",true);}finally{$("analyze").disabled=$("demo").disabled=$("speech-sample").disabled=false;}
}
$("run-form").onsubmit=e=>{e.preventDefault();run(async()=>{const s=$("srt").files[0],w=$("wav").files[0];if(!s||!w)throw Error("Choose an SRT and WAV file.");if(s.size>2e6||w.size>130e6)throw Error("Use SRT up to 2 MB and WAV up to 130 MB.");return {srt:await s.text(),wav:await w.arrayBuffer()};});};
$("demo").onclick=()=>{if($("tol").reportValidity())run(()=>DubSyncQA.sample(),"tones");};
$("speech-sample").onclick=()=>run(async()=>{
 const [s,w]=await Promise.all([fetch("samples/speech-check.srt"),fetch("samples/speech-check.wav")]);
 if(!s.ok||!w.ok)throw Error("The speech sample could not be loaded.");
 return {srt:await s.text(),wav:await w.arrayBuffer()};
},"speech-sample");
$("export").onclick=()=>{if(!report)return;const u=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)+"\n"],{type:"application/json"}));const a=document.createElement("a");a.href=u;a.download="dub-sync-qa-report.json";a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);};
