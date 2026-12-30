"""Full, frozen, resumable HQ internal and PartialSpoof external evaluation."""
from __future__ import annotations
import argparse,json,os,time,shutil
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import Wav2Vec2Model
from models.logmel_tcn import LogMelTCN
from models.adaptive_hybrid import AdaptiveHybrid
from models.ablation_hybrid import AblationHybrid
from training.cache_hybrid import AudioReader
from training.hybrid_selection import aligned_padding,receptive_field
from training.expanded_selection import atomic_json
from evaluation.independent_plan import load_plan,MODELS,file_hash
from evaluation.independent_metrics import ModelMetrics
from evaluation.independent_shards import read_shard,write_shard,shards

class FrozenPredictor:
    def __init__(self,root,plan):
        self.device=torch.device("cuda")
        self.models=[]
        for alias in MODELS:
            spec=plan["models"][alias]
            path=root/spec["path"]
            if file_hash(path)!=spec["sha256"]: raise RuntimeError("Checkpoint changed: "+alias)
            ck=torch.load(path,map_location="cpu",weights_only=True)
            if ck["epoch"]!=spec["epoch"] or ck["run"]!=spec["run"] or ck["thresholds"]!=spec["thresholds"] or ck["encoder"]!=plan["encoder"]:
                raise RuntimeError("Checkpoint/report mismatch: "+alias)
            model=LogMelTCN() if alias=="baseline" else AdaptiveHybrid() if alias=="complete_refined" else AblationHybrid(alias)
            model.load_state_dict(ck["model"],strict=True)
            model.requires_grad_(False); model.eval().to(self.device)
            self.models.append(model); del ck
        meta=plan["encoder"]
        self.enc=Wav2Vec2Model.from_pretrained(meta["model_id"],revision=meta["revision"],local_files_only=True,
                                              torch_dtype=torch.float16).eval()
        rf,hop=receptive_field(self.enc.config.conv_kernel,self.enc.config.conv_stride)
        if (rf,hop,self.enc.config.hidden_size)!=(400,320,1024): raise RuntimeError("Unexpected encoder geometry")
        self.enc.requires_grad_(False); self.enc.to(self.device)
        self.reader=AudioReader(root); self.rf=rf; self.hop=hop

    @torch.inference_mode()
    def predict(self,row):
        x=self.reader.read(row)
        mel,acoustic,target,t=self.reader.features(x,row)
        x=(x-x.mean())/x.std(unbiased=False).clamp_min(1e-5)
        left,right,want=aligned_padding(x.numel(),self.rf,self.hop)
        waveform=F.pad(x,(left,right)).unsqueeze(0).to(self.device,dtype=torch.float16)
        ssl=self.enc(input_values=waveform,return_dict=True).last_hidden_state
        if ssl.shape!=(1,t,1024) or want!=t or not torch.isfinite(ssl).all():
            raise RuntimeError("Encoder feature geometry or finite-value check failed")
        # Exactly the float16 stored feature values used in Phase 6, then float32 model inputs.
        ssl=ssl.to(torch.float16).float()
        mel=mel.to(torch.float16).to(self.device,dtype=torch.float32).unsqueeze(0)
        acoustic=acoustic.to(torch.float16).to(self.device,dtype=torch.float32).unsqueeze(0)
        valid=torch.ones((1,t),dtype=torch.bool,device=self.device)
        utterance=[]; frames=[]
        with torch.autocast(device_type="cuda",dtype=torch.float16):
            for alias,model in zip(MODELS,self.models):
                if alias=="baseline":
                    f,u=model(mel.transpose(1,2).contiguous(),valid)
                else:
                    f,u,*_=model(ssl,mel,acoustic,valid,0.)
                utterance.append(u.float().sigmoid().reshape(1))
                frames.append(f.float().sigmoid().reshape(t))
        u=torch.cat(utterance).cpu().numpy().astype(np.float32,copy=False)
        f=torch.stack(frames).cpu().numpy().astype(np.float32,copy=False)
        if not (np.isfinite(u).all() and np.isfinite(f).all()): raise ValueError("Nonfinite predicted scores")
        return target,u,f

    def close(self):
        for z in self.reader.archives.values(): z.close()
        del self.enc,self.models,self.reader
        torch.cuda.empty_cache()

def aggregate(rows,dest,plan,name):
    metrics={alias:ModelMetrics(plan["models"][alias]["thresholds"]) for alias in MODELS}
    known_frames=unknown_frames=annotated=partial_annotated=0; coverage={}
    for si,(start,rs,path) in enumerate(shards(rows,dest),1):
        data=read_shard(path,rs,plan)
        if data is None: raise RuntimeError("Missing/invalid evaluation shard: "+str(path))
        offsets,y,u,f=data
        known=y>=0; known_frames+=int(known.sum()); unknown_frames+=int((~known).sum())
        counts=np.add.reduceat(known.astype(np.int64),offsets[:-1])
        lens=np.diff(offsets)
        cats=np.array([r["category"] for r in rs]); langs=np.array([r["language"] for r in rs])
        annotated+=int((counts>0).sum()); partial_annotated+=int(((cats=="partial_fake")&(counts>0)).sum())
        for lang in set(langs.tolist()):
            m=langs==lang; c=coverage.setdefault(lang,{"utterances":0,"annotated_utterances":0,"partial_utterances":0,
                                                     "annotated_partial_utterances":0,"known_frames":0,"masked_frames":0})
            c["utterances"]+=int(m.sum()); c["annotated_utterances"]+=int((m&(counts>0)).sum())
            c["partial_utterances"]+=int((m&(cats=="partial_fake")).sum())
            c["annotated_partial_utterances"]+=int((m&(cats=="partial_fake")&(counts>0)).sum())
            c["known_frames"]+=int(counts[m].sum()); c["masked_frames"]+=int((lens[m]-counts[m]).sum())
        for i,alias in enumerate(MODELS): metrics[alias].add(rs,offsets,y,u[i],f[i])
        if si%50==0 or start+len(rs)==len(rows): print(f"{name}: metrics aggregation {start+len(rs)}/{len(rows)}",flush=True)
    return {"status":"INDEPENDENT_EVALUATION_COMPLETE","plan_fingerprint":plan["fingerprint"],"dataset":name,
            "dataset_manifest":plan["datasets"][name],"evaluated_utterances":len(rows),
            "all_manifest_rows_evaluated":True,"skipped_utterances":0,"annotated_utterances":annotated,
            "annotated_partial_utterances":partial_annotated,"known_frames":known_frames,"masked_frames":unknown_frames,
            "coverage_by_language":coverage,
            "notes":"All scores are from fixed checkpoints. All thresholded metrics evaluated at 0.5 or HQ validation's locked threshold. Test EER/AUC/AP are descriptive ranking statistics, not operating-point choices. Unknown frames masked. Partial frame metrics use annotated partial recordings; PartialSpoof partial/full subtype inferred from verified binary native intervals.",
            "models":{alias:m.report() for alias,m in metrics.items()}}

def run_dataset(root,name,rows,plan,get_predictor):
    out=root/"results"/"metrics"/"independent_test"
    report_path=out/(name+"_report.json")
    if report_path.exists():
        previous=json.loads(report_path.read_text(encoding="utf-8"))
        if previous.get("status")=="INDEPENDENT_EVALUATION_COMPLETE" and previous.get("plan_fingerprint")==plan["fingerprint"] and previous.get("evaluated_utterances")==len(rows):
            print(name,"already completed; using its locked report.",flush=True)
            return previous
        raise RuntimeError("Existing test report does not match locked plan.")
    dest=root/"results"/"test_predictions"/plan["fingerprint"]/name
    dest.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(dest).free<512*1024**2:
        raise RuntimeError("Less than 512 MiB free on project drive. Free space before continuing test scoring.")
    initial=time.time(); newly=0; done=0
    for start,rs,path in shards(rows,dest):
        if read_shard(path,rs,plan) is None:
            pred=get_predictor()
            write_shard(path,rs,plan,pred)
            newly+=len(rs)
        done+=len(rs)
        elapsed=time.time()-initial
        remaining=len(rows)-done
        rate=newly/max(elapsed,1e-6) if newly else 0.
        eta=remaining/rate/60 if rate else None
        print(f"{name}: {done}/{len(rows)} clips | {newly} newly scored | ETA {'estimating' if eta is None else str(round(eta,1))+' min'}",flush=True)
        atomic_json(out/(name+"_progress.json"),{"status":"SCORING","plan_fingerprint":plan["fingerprint"],
                    "completed_utterances":done,"total_utterances":len(rows),"newly_scored_this_run":newly})
    print(name,"all clips scored; calculating final metrics.",flush=True)
    report=aggregate(rows,dest,plan,name)
    atomic_json(report_path,report)
    atomic_json(out/(name+"_progress.json"),{"status":"COMPLETE","plan_fingerprint":plan["fingerprint"],
                    "completed_utterances":len(rows),"total_utterances":len(rows)})
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    args=p.parse_args(); root=args.root.resolve()
    if not torch.cuda.is_available(): raise SystemExit("CUDA unavailable.")
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    plan,datasets=load_plan(root)
    print("Frozen plan:",plan["fingerprint"],"models:",len(MODELS),flush=True)
    for k,v in plan["datasets"].items(): print(k,v["utterances"],"utterances",v["category_counts"],flush=True)
    predictor=None
    def get_predictor():
        nonlocal predictor
        if predictor is None: predictor=FrozenPredictor(root,plan)
        return predictor
    results={}
    try:
        for name in ("hq_internal","partialspoof_external"):
            results[name]=run_dataset(root,name,datasets[name],plan,get_predictor)
    finally:
        if predictor is not None: predictor.close()
    out=root/"results"/"metrics"/"independent_test"/"independent_test_report.json"
    report={"status":"BOTH_INDEPENDENT_TESTS_COMPLETE","plan_fingerprint":plan["fingerprint"],
            "model_order":list(MODELS),"model_checkpoint_hashes":{a:plan["models"][a]["sha256"] for a in MODELS},
            "train_or_threshold_tuning_on_tests":False,"full_test_manifests_evaluated":True,
            "hq_label_note":plan["hq_mapping"],"external_label_note":plan["external_mapping"],
            "datasets":results}
    atomic_json(out,report); print("Phase 8 complete:",out,flush=True)
if __name__=="__main__": main()
