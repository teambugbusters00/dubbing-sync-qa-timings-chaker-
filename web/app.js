"use strict";
const $=id=>document.getElementById(id);
const say=(s,bad=false)=>{$("status").textContent=s;$("status").className=bad?"error":"";};
const fmt=ms=>((ms??0)/1000).toFixed(2)+" s";
const range=pair=>pair?fmt(pair[0])+" – "+fmt(pair[1]):"None";
let report=null, audioURL=null;
function show(r,wav){
 report=r;$("rows").replaceChildren();
 $("summary").textContent=r.review_cues+" of "+r.cues.length+" cues need review";
 if(audioURL)URL.revokeObjectURL(audioURL);
 audioURL=URL.createObjectURL(new Blob([wav],{type:"audio/wav"}));$("player").src=audioURL;
 $("extra").textContent=r.unassigned_activity_ms.length?"Unassigned activity: "+r.unassigned_activity_ms.map(range).join(", "):"No unassigned activity.";
 for(const cue of r.cues){const tr=document.createElement("tr");
 const append=(message,cls)=>{const td=document.createElement("td");td.textContent=message;if(cls)td.className=cls;tr.append(td);};
 const seek=document.createElement("button");seek.className="secondary";seek.textContent="#"+cue.cue+" · "+range(cue.expected_ms);
 seek.onclick=()=>{const player=$("player");if(player.readyState===0){say("Audio is still loading. Try again.");return;}player.currentTime=Math.min(player.duration,cue.expected_ms[0]/1000);player.play().catch(()=>say("Use the audio controls to start playback."));};
 const td=document.createElement("td");td.append(seek);tr.append(td);
 append(cue.text);append(range(cue.observed_ms));append(cue.flags.length?cue.flags.map(x=>x.replace(/_/g," ")).join(", "):"On time",cue.flags.length?"flag":"clean");$("rows").append(tr);}
 $("result").hidden=false;
}
async function run(source,isDemo=false) {
 say("Analyzing…");$("analyze").disabled=$("demo").disabled=true;
 try{await new Promise(r=>requestAnimationFrame(r));const data=await source();const r=DubSyncQA.analyze(data.srt,data.wav,Number($("tol").value));show(r,data.wav);say(isDemo?"Synthetic sample loaded. The audio contains tones, not speech.":"Analysis complete.");}
 catch(e){say(e.message||"Could not analyze these inputs.",true);}finally{$("analyze").disabled=$("demo").disabled=false;}
}
$("run-form").onsubmit=e=>{e.preventDefault();run(async()=>{const s=$("srt").files[0],w=$("wav").files[0];if(!s||!w)throw Error("Choose an SRT and WAV file.");if(s.size>2e6||w.size>130e6)throw Error("Use SRT up to 2 MB and WAV up to 130 MB.");return {srt:await s.text(),wav:await w.arrayBuffer()};});};
$("demo").onclick=()=>{if($("tol").reportValidity())run(()=>DubSyncQA.sample(),true);};
$("export").onclick=()=>{if(!report)return;const u=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)+"\n"],{type:"application/json"}));const a=document.createElement("a");a.href=u;a.download="dub-sync-qa-report.json";a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);};
