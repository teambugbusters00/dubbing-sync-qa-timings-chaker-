"use strict";
(() => {
const stamp = /^(\d{2,}):([0-5]\d):([0-5]\d)[,.](\d{3})$/;
const time = s => {const m=stamp.exec(s);if(!m)throw Error("Invalid SRT timestamp.");return ((+m[1]*60 + +m[2])*60 + +m[3])*1000 + +m[4];};
function parseSrt(source) {
 const blocks=source.replace(/^\uFEFF/,"").replace(/\r\n?/g,"\n").trim().split(/\n[ \t]*\n/);
 let end=0;
 return blocks.map(block=>{const [id,line,...rest]=block.split("\n");
 const m=/^([\d:,.]+)\s*-->\s*([\d:,.]+)(?:\s+.*)?$/.exec((line||"").trim());
 if(!/^\d+$/.test(id.trim())||!m||!rest.join("").trim())throw Error("Expected numbered SRT cues with timing and text.");
 const start=time(m[1]),stop=time(m[2]);if(stop<=start||start<end)throw Error("Cues must be ordered and non-overlapping.");
 end=stop;return {cue:+id,start,end:stop,text:rest.join("\n")};});
}
function readWav(buffer) {
 const v=new DataView(buffer);
 const tag=i=>String.fromCharCode(...new Uint8Array(buffer,i,4));
 if(v.byteLength<44||tag(0)!=="RIFF"||tag(8)!=="WAVE")throw Error("Not a PCM WAV file.");
 let fmt=null,pcm=null; const limit=v.getUint32(4,true)+8;
 if(limit>v.byteLength)throw Error("WAV file is truncated.");
 for(let i=12;i+8<=limit;){const n=v.getUint32(i+4,true), start=i+8;
 if(start+n>limit)throw Error("WAV chunk is truncated.");
 if(tag(i)==="fmt "&&n>=16)fmt={format:v.getUint16(start,true),channels:v.getUint16(start+2,true),rate:v.getUint32(start+4,true),align:v.getUint16(start+12,true),bits:v.getUint16(start+14,true)};
 if(tag(i)==="data"&&!pcm)pcm={start,length:n};
 i=start+n+(n%2);}
 if(!fmt||!pcm||fmt.format!==1||fmt.channels!==1||fmt.bits!==16||fmt.align!==2||fmt.rate<1000||pcm.length%2)throw Error("Use a mono, 16-bit PCM dialogue-stem WAV.");
 const count=pcm.length/2,duration=Math.round(1000*count/fmt.rate);if(duration>20*60*1000)throw Error("Use a clip no longer than 20 minutes.");
 return {view:v,offset:pcm.start,count,rate:fmt.rate,duration};
}
function resample16k({view, offset, count, rate}) {
    const at = i => view.getInt16(offset + 2 * i, true) / 32768;
    const ratio = rate / 16000;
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

function detectWav(buffer, floor=-36) {
 const {view:v,offset,count,rate,duration}=readWav(buffer);
 const step=Math.max(1,Math.round(rate/100)),level=(32768*10**(floor/20))**2;
 let start=null;const spans=[],ms=f=>Math.round(1000*f/rate);
 for(let i=0;i<count;i+=step){const end=Math.min(i+step,count);let sum=0;
 for(let j=i;j<end;j++){const x=v.getInt16(offset+2*j,true);sum+=x*x;}
 if(sum>=level*(end-i)){if(start===null)start=i;}else if(start!==null){spans.push([ms(start),ms(i)]);start=null;}}
 if(start!==null)spans.push([ms(start),duration]);const merged=[];
 for(const s of spans){const last=merged[merged.length-1];if(last&&s[0]-last[1]<=120)last[1]=s[1];else merged.push(s);}
 return {spans:merged.filter(s=>s[1]-s[0]>=100),duration};
}
function review(cues,spans,duration,tolerance) {
 const assigned=cues.map(()=>[]),ties=cues.map(()=>[]),unassigned=[];
 for(const pair of spans){const [lo,hi]=pair;const overlap=cues.map(c=>Math.max(0,Math.min(hi,c.end)-Math.max(lo,c.start)));
 let best=overlap.reduce((a,b)=>Math.max(a,b),0), winners=[];
 if(best>0)winners=overlap.flatMap((v,i)=>v===best?[i]:[]);
 else {const distance=cues.map(c=>Math.max(lo-c.end,c.start-hi,0));best=distance.reduce((a,b)=>Math.min(a,b),Infinity);if(best<=450)winners=distance.flatMap((v,i)=>v===best?[i]:[]);}
 if(winners.length===1)assigned[winners[0]].push(pair);else if(winners.length>1)winners.forEach(i=>ties[i].push(pair));else unassigned.push(pair);}
 const rows=cues.map((c,i)=>{const a=assigned[i], flags=[], observed=a.length?[a[0][0],a[a.length-1][1]]:null;
 if(c.end>duration)flags.push("reference_extends_past_audio");if(ties[i].length)flags.push("ambiguous_activity");
 if(!observed&&!ties[i].length&&c.start<duration)flags.push("missing_activity");
 let offsets=null;if(observed){const ds=observed[0]-c.start,de=observed[1]-c.end;offsets={start_ms:ds,end_ms:de};
 if(Math.abs(ds)>tolerance)flags.push(ds>0?"late_start":"early_start");if(Math.abs(de)>tolerance)flags.push(de>0?"late_end":"early_end");}
 return {cue:c.cue,text:c.text,expected_ms:[c.start,c.end],observed_ms:observed,offsets,flags,ambiguous_segments_ms:ties[i]};});
 return {audio_duration_ms:duration,tolerance_ms:tolerance,cues:rows,review_cues:rows.filter(r=>r.flags.length).length,unassigned_activity_ms:unassigned,activity_floor_dbfs:-36};
}
function analyze(srt,wav,tolerance=180){if(!Number.isInteger(tolerance)||tolerance<0)throw Error("Enter a non-negative whole-number tolerance.");const cues=parseSrt(srt);if(cues.length>5000)throw Error("Use at most 5,000 cues.");const a=detectWav(wav);return review(cues,a.spans,a.duration,tolerance);}
function sample(){
 const activity=[[500,1300],[2300,2800],[3500,4000],[6700,7500],[8100,8350]];
 const expected=[[500,1300],[2000,2800],[3500,4300],[5000,5800],[6500,7300]];
 const stamp=ms=>"00:00:"+String(Math.floor(ms/1000)).padStart(2,"0")+","+String(ms%1000).padStart(3,"0");
 const srt=expected.map(([a,b],i)=>[i+1,stamp(a)+" --> "+stamp(b),"Synthetic cue "+(i+1)].join("\n")).join("\n\n")+"\n";
 const rate=8000,n=rate*9, wav=new ArrayBuffer(44+n*2),d=new DataView(wav), label=(i,s)=>[...s].forEach((c,j)=>d.setUint8(i+j,c.charCodeAt(0)));
 label(0,"RIFF");d.setUint32(4,36+n*2,true);label(8,"WAVE");label(12,"fmt ");d.setUint32(16,16,true);d.setUint16(20,1,true);d.setUint16(22,1,true);d.setUint32(24,rate,true);d.setUint32(28,rate*2,true);d.setUint16(32,2,true);d.setUint16(34,16,true);label(36,"data");d.setUint32(40,n*2,true);
 for(const [a,b] of activity)for(let i=a*8;i<b*8;i++)d.setInt16(44+i*2,9000*Math.sin(2*Math.PI*220*i/rate),true);
 return {srt,wav};
}
const api={analyze,sample,parseSrt,readWav,resample16k,detectWav,review};if(typeof module!=="undefined")module.exports=api;else globalThis.DubSyncQA=api;
})();
