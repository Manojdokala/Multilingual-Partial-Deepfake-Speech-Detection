"use strict";
const $ = (id) => document.getElementById(id);
const pct = (v) => v == null ? "—" : (v * 100).toFixed(2) + "%";
const sec = (v) => Number(v).toFixed(2) + " s";
const raw = (v) => v == null ? "—" : Number(v).toFixed(4);
const aliases = {baseline:"LogMelTCN baseline",complete_refined:"Complete proposed model",no_localization_loss:"Without localization loss",no_grl:"Without GRL",fixed_fusion:"Fixed fusion",uniform_temporal:"Uniform temporal weights",no_acoustic_descriptors:"Without acoustic descriptors"};
let selected = null, metadata = null, result = null, busy = false;
const hide = (el, yes) => el.classList.toggle("hidden", yes);
const element = (tag, cls, text) => { const e=document.createElement(tag); if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e; };
function showTab(name) {
  if(!["analyze","evaluation","model"].includes(name))name="analyze";
  document.querySelectorAll(".page").forEach(p=>p.classList.toggle("active",p.id===name));
  document.querySelectorAll(".nav-button").forEach(b=>{const active=b.dataset.tab===name;b.classList.toggle("active",active);b.setAttribute("aria-current",active?"page":"false");});
  if(name==="analyze"&&result)requestAnimationFrame(drawAll);
  window.scrollTo({top:0,behavior:"instant"});
}
document.querySelectorAll(".nav-button").forEach(b=>b.addEventListener("click",()=>{location.hash=b.dataset.tab;}));
document.querySelectorAll("[data-go]").forEach(b=>b.addEventListener("click",()=>{location.hash=b.dataset.go;}));
window.addEventListener("hashchange",()=>showTab(location.hash.slice(1)));
showTab(location.hash.slice(1));
function setError(message) { $("error").textContent=message;hide($("error"),!message); }
function updateControls() {
  $("analyze-button").disabled=busy||!selected||!metadata;
  $("example-button").disabled=busy||!metadata||!$("example").value;
  $("choose").disabled=busy; $("file").disabled=busy;
  $("example").disabled=busy||!metadata;
  hide($("busy"),!busy);
}
function chooseFile(file) {
  if(!file||busy)return;
  if(file.size>25*1024*1024) {setError("Choose a recording smaller than 25 MB.");return;}
  if(!/\.(wav|flac|mp3)$/i.test(file.name)){setError("Please choose a WAV, FLAC or MP3 recording.");return;}
  selected=file;$("chosen-name").textContent=file.name+" · "+(file.size/1024/1024).toFixed(2)+" MB";setError("");updateControls();
}
$("choose").addEventListener("click",e=>{e.stopPropagation();if(!busy)$("file").click();});
$("dropzone").addEventListener("click",e=>{if(!busy&&e.target!==$("file"))$("file").click();});
$("dropzone").addEventListener("keydown",e=>{if(e.target===$("dropzone")&&(e.key==="Enter"||e.key===" ")){e.preventDefault();if(!busy)$("file").click();}});
$("file").addEventListener("change",()=>chooseFile($("file").files[0]));
["dragenter","dragover"].forEach(n=>$("dropzone").addEventListener(n,e=>{e.preventDefault();if(!busy)$("dropzone").classList.add("dragover");}));
["dragleave","drop"].forEach(n=>$("dropzone").addEventListener(n,e=>{e.preventDefault();$("dropzone").classList.remove("dragover");}));
$("dropzone").addEventListener("drop",e=>chooseFile(e.dataTransfer.files[0]));
$("example").addEventListener("change",updateControls);
async function requestAnalysis(url,options) {
  if(busy)return;busy=true;setError("");updateControls();
  try {
    const response=await fetch(url,options);const data=await response.json();
    if(!response.ok)throw Error(data.error||"Analysis failed.");
    result=data;renderResult(data);$("connection-text").textContent="GPU model loaded";
  } catch(e){setError(e.message+(result?" · Previous result retained.":""));}
  finally{busy=false;updateControls();}
}
$("analyze-button").addEventListener("click",()=>{if(selected)requestAnalysis("/api/analyze",{method:"POST",headers:{"Content-Type":"application/octet-stream","X-Filename":encodeURIComponent(selected.name)},body:selected});});
$("example-button").addEventListener("click",()=>requestAnalysis("/api/example?id="+encodeURIComponent($("example").value),{method:"POST"}));
function renderResult(r){
  const n=r.flagged_regions.length, state=r.utterance_flagged?"flagged":n?"caution":"clear";
  $("decision-block").className="decision "+state;
  $("decision-icon").textContent=r.utterance_flagged?"!":n?"◐":"✓";
  $("decision-title").textContent=r.utterance_flagged?"Manipulation flagged":n?"Utterance below threshold":"Below locked thresholds";
  $("decision-subtitle").textContent=r.utterance_flagged?"Utterance score reached the locked threshold.":n?"One or more frame regions are still flagged.":"No frame regions reached the locked threshold.";
  $("analysis-time").textContent=sec(r.analysis_seconds);
  $("utterance-score").textContent=raw(r.utterance_score);
  $("meter-value").style.width=(r.utterance_score*100)+"%";$("meter-value").style.background=r.utterance_flagged?"#fa686d":"#44d8c2";
  $("meter-tick").style.left=(r.utterance_threshold*100)+"%";
  $("utterance-threshold").textContent="Locked "+raw(r.utterance_threshold);
  $("audio-duration").textContent=sec(r.duration_s);$("segments-count").textContent=n;
  $("flagged-duration").textContent=sec(r.flagged_duration_s);$("flagged-fraction").textContent=pct(r.flagged_fraction);
  $("decision-note").textContent=r.utterance_flagged&&!n?"Utterance flagged, but no frame meets the localization threshold. These heads are separate.":"Independent utterance and frame decisions. Raw model scores are not probability-calibrated.";
  $("result-filename").textContent=r.filename;$("timeline-duration").textContent=sec(r.duration_s);$("threshold-label").textContent="Locked threshold "+raw(r.frame_threshold);
  $("region-count").textContent=n;
  $("audio").src="data:audio/wav;base64,"+r.audio_wav_base64;
  hide($("timeline-empty"),true);hide($("timeline-result"),false);
  hide($("reference"),!r.dataset_reference);hide($("reference-legend"),!r.dataset_reference);
  if(r.dataset_reference){const d=r.dataset_reference;$("reference").replaceChildren(element("strong",null,"Dataset reference · "+d.dataset+" · "+d.language),element("span",null,d.reference_label+". Blue markers are reference regions, not model predictions."));}
  $("region-rows").replaceChildren();
  if(n){
    r.flagged_regions.forEach((region,i)=>{
      const tr=element("tr");
      [String(i+1),sec(region.start_s),sec(region.end_s),sec(region.duration_s),raw(region.mean_score)].forEach(t=>tr.append(element("td",null,t)));
      const td=element("td"),b=element("button","seek","Play");b.type="button";
      b.setAttribute("aria-label","Play region "+(i+1));
      b.addEventListener("click",()=>{$("audio").currentTime=region.start_s;$("audio").play().catch(()=>{});drawAll();});
      td.append(b);tr.append(td);$("region-rows").append(tr);
    });
  }
  hide($("region-table-wrap"),!n);hide($("region-empty"),!!n);$("region-empty").textContent="No frames reached the locked threshold.";
  $("csv-button").disabled=!n;$("json-button").disabled=false;
  requestAnimationFrame(drawAll);
}
function canvasContext(canvas) {
  const rect=canvas.getBoundingClientRect(), dpr=window.devicePixelRatio||1;
  if(rect.width<1||rect.height<1)return null;
  const w=rect.width,h=rect.height;
  canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
  const c=canvas.getContext("2d");c.scale(dpr,dpr);
  return {c,w,h,left:12,right:w-12,top:11,bottom:h-24};
}
function timeText(t){return t>=60?Math.floor(t/60)+":"+String(Math.floor(t%60)).padStart(2,"0"):t.toFixed(1)+"s";}
function drawAxes(p,r){
  const {c,left,right,bottom,top}=p;
  c.font="10px Segoe UI, sans-serif";c.strokeStyle="#293537";c.fillStyle="#9aa8aa";c.lineWidth=1;
  for(let i=0;i<=4;i++){const x=left+(right-left)*i/4;c.beginPath();c.moveTo(x,top);c.lineTo(x,bottom);c.stroke();c.textAlign=i===0?"left":i===4?"right":"center";c.fillText(timeText(r.duration_s*i/4),x,bottom+15);}
}
function drawWave(r){
  const p=canvasContext($("waveform"));if(!p)return;
  const {c,left,right,top,bottom}=p;const mid=(top+bottom)/2;
  drawAxes(p,r);
  const at=t=>left+(right-left)*t/r.duration_s;
  r.flagged_regions.forEach(s=>{c.fillStyle="#fa686d22";c.fillRect(at(s.start_s),top,Math.max(1,at(s.end_s)-at(s.start_s)),bottom-top);});
  c.beginPath();c.strokeStyle="#536164";c.moveTo(left,mid);c.lineTo(right,mid);c.stroke();
  const n=r.waveform.length,step=(right-left)/n,amp=(bottom-top)*.43;
  for(let i=0;i<n;i++){
    const [lo,hi]=r.waveform[i],x=left+(i+.5)*step,t=(i+.5)*r.duration_s/n;
    const fi=Math.min(r.frame_scores.length-1,Math.floor(t/.02));
    c.strokeStyle=r.frame_scores[fi]>=r.frame_threshold?"#fa686d":"#3ed2bd";
    c.lineWidth=Math.max(.8,Math.min(2.2,step*.72));c.beginPath();c.moveTo(x,mid-hi*amp);c.lineTo(x,mid-lo*amp);c.stroke();
  }
  if(r.dataset_reference){c.fillStyle="#8fa9f9";r.dataset_reference.regions.forEach(s=>c.fillRect(at(s.start_s),bottom-4,Math.max(1,at(s.end_s)-at(s.start_s)),3));}
  drawPlayhead(p,r);
}
function drawScore(r){
  const p=canvasContext($("scorechart"));if(!p)return;
  const {c,left,right,top,bottom}=p;
  drawAxes(p,r);const y=s=>bottom-(bottom-top)*s;
  r.flagged_regions.forEach(s=>{c.fillStyle="#fa686d1c";c.fillRect(left+(right-left)*s.start_s/r.duration_s,top,Math.max(1,(right-left)*(s.end_s-s.start_s)/r.duration_s),bottom-top);});
  c.strokeStyle="#edba6b";c.setLineDash([5,4]);c.beginPath();c.moveTo(left,y(r.frame_threshold));c.lineTo(right,y(r.frame_threshold));c.stroke();c.setLineDash([]);
  const n=r.frame_scores.length;
  c.lineWidth=1.4;c.strokeStyle="#44d8c2";c.beginPath();
  for(let i=0;i<n;i++){const x=left+(right-left)*Math.min((i+.5)*.02,r.duration_s)/r.duration_s;if(i===0)c.moveTo(x,y(r.frame_scores[i]));else c.lineTo(x,y(r.frame_scores[i]));}
  c.stroke();
  c.fillStyle="#9aa8aa";c.font="9px Segoe UI";c.textAlign="left";c.fillText("1.0",left+3,top+8);c.fillText("0.0",left+3,bottom-3);
  drawPlayhead(p,r);
}
function drawPlayhead(p,r){
  const {c,left,right,top,bottom}=p;
  const x=left+(right-left)*Math.min($("audio").currentTime||0,r.duration_s)/r.duration_s;
  c.strokeStyle="#ffffff";c.lineWidth=1.2;c.beginPath();c.moveTo(x,top);c.lineTo(x,bottom);c.stroke();
}
function drawAll(){if(result){drawWave(result);drawScore(result);}}
function eventTime(e,canvas){const rect=canvas.getBoundingClientRect();return Math.min(result.duration_s,Math.max(0,(e.clientX-rect.left-12)/(rect.width-24)*result.duration_s));}
[$("waveform"),$("scorechart")].forEach(canvas=>{
  canvas.addEventListener("click",e=>{if(result){$("audio").currentTime=eventTime(e,canvas);drawAll();}});
  canvas.addEventListener("mousemove",e=>{if(result){const t=eventTime(e,canvas),s=result.frame_scores[Math.min(result.frame_scores.length-1,Math.floor(t/.02))];$("cursor-label").textContent=sec(t)+" · score "+raw(s);}});
  canvas.addEventListener("mouseleave",()=>{if(result)$("cursor-label").textContent=sec($("audio").currentTime||0);});
});
$("audio").addEventListener("timeupdate",()=>{if(result){$("cursor-label").textContent=sec($("audio").currentTime);drawAll();}});
$("audio").addEventListener("loadedmetadata",drawAll);
window.addEventListener("resize",()=>requestAnimationFrame(drawAll));
function download(data,name,type){
  const url=URL.createObjectURL(new Blob([data],{type})),a=element("a");
  a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),2000);
}
$("csv-button").addEventListener("click",()=>{
  if(!result)return;
  const lines=["start_s,end_s,duration_s,mean_score,peak_score",...result.flagged_regions.map(v=>[v.start_s,v.end_s,v.duration_s,v.mean_score,v.peak_score].map(x=>x.toFixed(5)).join(","))];
  download(lines.join("\r\n"),"flagged_regions.csv","text/csv;charset=utf-8");
});
$("json-button").addEventListener("click",()=>{
  if(!result)return;
  const {audio_wav_base64,waveform,...report}=result;
  report.disclaimer="Research prototype; model scores are not calibrated probabilities or evidence of authenticity. Thresholds fixed before independent testing.";
  download(JSON.stringify(report,null,2),"speech_analysis_report.json","application/json");
});
function stat(label,value){const d=element("div");d.append(element("span",null,label),element("strong",null,value));return d;}
function barPair(label,a,b){
  const div=element("div","compact-bar"),head=element("div","compact-bar-head");
  head.append(element("span",null,label),element("strong",null,pct(b)));div.append(head);
  [["Baseline",a,true],["Proposed",b,false]].forEach(([name,val,base])=>{
    const row=element("div","bar-row"),track=element("div","bar-track"),fill=element("div","bar-fill"+(base?" base":""));
    fill.style.width=((val??0)*100)+"%";track.append(fill);
    row.append(element("span",null,name),track,element("span",null,pct(val)));div.append(row);
  });return div;
}
function renderEvaluation(e){
  $("eval-panels").replaceChildren();
  const formatInt=n=>Number(n).toLocaleString("en-US");
  for(const [key,label] of [["hq_internal","HQ-MPSD"],["partialspoof_external","PartialSpoof"]]){
    const ds=e[key],a=ds.models.baseline,b=ds.models.complete_refined;
    const card=element("section","panel eval-card"),head=element("div","panel-head"),heading=element("div");
    heading.append(element("h2",null,label),element("p",null,formatInt(ds.count)+" recordings · "+(key==="hq_internal"?"speaker-disjoint internal test":"independent external test")));
    head.append(heading,element("span","chip",key==="hq_internal"?"INTERNAL":"EXTERNAL"));card.append(head);
    const hero=element("div","eval-hero");hero.append(element("strong",null,pct(b.auc)),element("span",null,"ROC-AUC"));card.append(hero);
    card.append(barPair("Balanced accuracy · locked thresholds",a.locked_balanced_accuracy,b.locked_balanced_accuracy),barPair("Partial-frame F1 · locked thresholds",a.locked_partial_f1,b.locked_partial_f1),barPair("Partial-frame average precision",a.partial_ap,b.partial_ap));
    const g=element("div","stat-grid");g.append(stat("EER",pct(b.eer)),stat("Locked accuracy",pct(b.locked_accuracy)),stat("Locked false-positive rate",pct(b.locked_fpr)),stat("Locked false-negative rate",pct(b.locked_fnr)));card.append(g);
    $("eval-panels").append(card);
  }
  $("ablation-rows").replaceChildren();
  for(const [name,m] of Object.entries(e.partialspoof_external.models)){
    const tr=element("tr",name==="complete_refined"?"row-primary":null);
    [aliases[name]||name,pct(m.auc),pct(m.eer),pct(m.locked_balanced_accuracy),pct(m.locked_partial_f1),pct(m.partial_ap)].forEach(t=>tr.append(element("td",null,t)));
    $("ablation-rows").append(tr);
  }
}
async function loadStatus(){
  try{
    const response=await fetch("/api/status");if(!response.ok)throw Error("Local model metadata unavailable.");
    metadata=await response.json();
    $("connection-text").textContent=metadata.loaded?"GPU model loaded":"Checkpoint verified";
    $("gpu").textContent=metadata.gpu.replace("NVIDIA GeForce ","");
    const t=metadata.thresholds;$("model-frame-threshold").textContent=raw(t.partial_frame_max_f1);$("model-utt-threshold").textContent=raw(t.utterance_eer);
    $("utterance-threshold").textContent="Locked "+raw(t.utterance_eer);$("meter-tick").style.left=(t.utterance_eer*100)+"%";
    $("detail-checkpoint").textContent=metadata.checkpoint_sha256;$("detail-revision").textContent=metadata.encoder_revision;$("detail-plan").textContent=metadata.plan_fingerprint;
    $("example").replaceChildren();const empty=element("option",null,metadata.examples.length?"Select a labeled recording":"No local examples available");empty.value="";$("example").append(empty);
    metadata.examples.forEach(x=>{const op=element("option",null,x.dataset+" · "+x.language+" · "+x.label);op.value=x.id;$("example").append(op);});
    renderEvaluation(metadata.evaluation);
  }catch(e){$("connection").classList.add("error-status");$("connection-text").textContent="Model unavailable";setError(e.message);}
  updateControls();
}
loadStatus();
