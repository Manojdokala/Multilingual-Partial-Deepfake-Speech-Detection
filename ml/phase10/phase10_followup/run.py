"""Score the seven new fixed checkpoints using one shared encoder pass per clip."""
from __future__ import annotations
import argparse,os,shutil,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import Wav2Vec2Model
from models.logmel_tcn import LogMelTCN
from models.adaptive_hybrid import AdaptiveHybrid
from phase10_control.model import SSLOnlyControl
from training.cache_hybrid import AudioReader
from training.hybrid_selection import aligned_padding,receptive_field
from training.expanded_selection import atomic_json
from evaluation.independent_plan import file_hash
from evaluation.independent_metrics import ModelMetrics
from evaluation.independent_shards import read_shard,write_shard,shards
from phase10_followup.protocol import prepare,combine,DATASETS,NEW_ORDER,OLD_ALIASES

class Predictor:
    def __init__(self,root,plan):
        self.device=torch.device("cuda")
        self.models=[]
        for alias in plan["model_order"]:
            spec=plan["models"][alias];path=root/spec["path"]
            if file_hash(path)!=spec["sha256"]:raise RuntimeError("Checkpoint changed: "+alias)
            ck=torch.load(path,map_location="cpu",weights_only=True)
            if (ck["epoch"]!=spec["epoch"] or ck["run"]!=spec["run"] or ck["thresholds"]!=spec["thresholds"]
                or ck["encoder"]!=plan["encoder"]):
                raise RuntimeError("Checkpoint/report mismatch: "+alias)
            v=spec["variant"]
            model=LogMelTCN() if v=="logmel_baseline" else AdaptiveHybrid() if v=="complete_refined" else SSLOnlyControl()
            model.load_state_dict(ck["model"],strict=True);model.requires_grad_(False);model.eval().to(self.device)
            self.models.append((v,model));del ck
        meta=plan["encoder"]
        self.enc=Wav2Vec2Model.from_pretrained(meta["model_id"],revision=meta["revision"],local_files_only=True,
                                              torch_dtype=torch.float16).eval()
        rf,hop=receptive_field(self.enc.config.conv_kernel,self.enc.config.conv_stride)
        if (rf,hop,self.enc.config.hidden_size)!=(400,320,1024):raise RuntimeError("Unexpected encoder geometry.")
        self.enc.requires_grad_(False);self.enc.to(self.device)
        self.reader=AudioReader(root);self.rf=rf;self.hop=hop

    @torch.inference_mode()
    def predict(self,row):
        x=self.reader.read(row);mel,acoustic,target,t=self.reader.features(x,row)
        x=(x-x.mean())/x.std(unbiased=False).clamp_min(1e-5)
        left,right,want=aligned_padding(x.numel(),self.rf,self.hop)
        wave=F.pad(x,(left,right)).unsqueeze(0).to(self.device,dtype=torch.float16)
        ssl=self.enc(input_values=wave,return_dict=True).last_hidden_state
        if ssl.shape!=(1,t,1024) or want!=t or not torch.isfinite(ssl).all():
            raise RuntimeError("Bad encoder feature shape or value.")
        ssl=ssl.to(torch.float16).float()
        mel=mel.to(torch.float16).to(self.device,dtype=torch.float32).unsqueeze(0)
        acoustic=acoustic.to(torch.float16).to(self.device,dtype=torch.float32).unsqueeze(0)
        valid=torch.ones((1,t),dtype=torch.bool,device=self.device)
        us=[];fs=[]
        with torch.autocast(device_type="cuda",dtype=torch.float16):
            for v,model in self.models:
                if v=="logmel_baseline":f,u=model(mel.transpose(1,2).contiguous(),valid)
                else:f,u,*_=model(ssl,mel,acoustic,valid,0.)
                us.append(u.float().sigmoid().reshape(1));fs.append(f.float().sigmoid().reshape(t))
        u=torch.cat(us).cpu().numpy().astype(np.float32,copy=False)
        f=torch.stack(fs).cpu().numpy().astype(np.float32,copy=False)
        if not (np.isfinite(u).all() and np.isfinite(f).all()):raise ValueError("Nonfinite scores.")
        return target,u,f

    def close(self):
        for z in self.reader.archives.values():z.close()
        del self.enc,self.models,self.reader
        torch.cuda.empty_cache()

def run_dataset(root,name,rows,plan,original,old_report,get_predictor):
    out=root/"results/metrics/phase10"
    dest=root/"results/test_predictions_phase10c"/plan["fingerprint"]/name
    old_dest=root/"results/test_predictions"/original["fingerprint"]/name
    dest.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(dest).free<1024**3:raise RuntimeError("At least 1 GiB free space required.")
    metrics={alias:ModelMetrics(plan["models"][alias]["thresholds"]) for alias in NEW_ORDER}
    done=newly=known_frames=unknown_frames=annotated=partial_annotated=0;start_time=time.time()
    # Exactly seven new models, the same number as Phase 8; the original shard
    # helpers enforce this shape. Fingerprints and folders are distinct.
    for start,rs,path in shards(rows,dest):
        old=read_shard(old_dest/path.name,rs,original)
        if old is None:raise RuntimeError("Missing or invalid original Phase 8 prediction shard: "+str(old_dest/path.name))
        data=read_shard(path,rs,plan)
        if data is None:
            write_shard(path,rs,plan,get_predictor());data=read_shard(path,rs,plan);newly+=len(rs)
        if data is None:raise RuntimeError("New prediction shard not valid: "+str(path))
        off,y,u,f=data
        if not np.array_equal(off,old[0]) or not np.array_equal(y,old[1]):
            raise RuntimeError("New targets differ from the verified original Phase 8 grid: "+str(path))
        known=y>=0;known_frames+=int(known.sum());unknown_frames+=int((~known).sum())
        n=np.add.reduceat(known.astype(np.int64),off[:-1])
        partial=np.array([r["category"]=="partial_fake" for r in rs])
        annotated+=int((n>0).sum());partial_annotated+=int(((n>0)&partial).sum())
        for i,alias in enumerate(NEW_ORDER):metrics[alias].add(rs,off,y,u[i],f[i])
        done+=len(rs)
        elapsed=time.time()-start_time;rate=newly/max(elapsed,1e-6) if newly else 0
        eta=(len(rows)-done)/rate/60 if rate else None
        print(f"{name}: {done}/{len(rows)} clips | new {newly} | ETA {'estimating' if eta is None else str(round(eta,1))+' min'}",flush=True)
        atomic_json(out/("phase10c_"+name+"_progress.json"),{"status":"SCORING_AND_AGGREGATING","plan_fingerprint":plan["fingerprint"],
                    "completed_utterances":done,"total_utterances":len(rows),"newly_scored_this_run":newly})
        del old,data
    for key,value in (("evaluated_utterances",done),("known_frames",known_frames),("masked_frames",unknown_frames),
                      ("annotated_utterances",annotated),("annotated_partial_utterances",partial_annotated)):
        if old_report[key]!=value:raise RuntimeError("Coverage differs from Phase 8: "+key)
    report={"status":"FOLLOWUP_DATASET_COMPLETE","plan_fingerprint":plan["fingerprint"],"dataset":name,
            "evaluated_utterances":done,"known_frames":known_frames,"masked_frames":unknown_frames,
            "annotated_utterances":annotated,"annotated_partial_utterances":partial_annotated,"skipped_utterances":0,
            "all_target_grids_match_phase8":True,"models":{alias:m.report() for alias,m in metrics.items()}}
    atomic_json(out/("phase10c_"+name+"_report.json"),report)
    atomic_json(out/("phase10c_"+name+"_progress.json"),{"status":"COMPLETE","plan_fingerprint":plan["fingerprint"],
                "completed_utterances":done,"total_utterances":len(rows),"newly_scored_this_run":newly})
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    a=p.parse_args();root=a.root.resolve()
    if not torch.cuda.is_available():raise SystemExit("CUDA unavailable; use the existing working venv.")
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    plan,rows,old_plan,old_report=prepare(root)
    print("Follow-up locked plan:",plan["fingerprint"],flush=True)
    print("Seven new models. Reusing existing Phase 8 seed-42 scores for baseline and complete model.",flush=True)
    predictor=None
    def get_predictor():
        nonlocal predictor
        if predictor is None:predictor=Predictor(root,plan)
        return predictor
    results={};out=root/"results/metrics/phase10"
    def save():
        complete=set(results)==set(DATASETS)
        report={"status":"PHASE10C_FOLLOWUP_TEST_COMPLETE" if complete else "PHASE10C_IN_PROGRESS",
                "plan_fingerprint":plan["fingerprint"],"original_plan_fingerprint":plan["original_plan_fingerprint"],
                "all_seeds":[42,43,44],"model_checkpoint_hashes":{k:v["sha256"] for k,v in plan["models"].items()},
                "reused_phase8_models":OLD_ALIASES,"reused_phase8_checkpoint_hashes":{a:old_plan["models"][k]["sha256"] for a,k in OLD_ALIASES.items()},"test_sets_already_observed_in_phase8":True,
                "train_or_threshold_tuning_on_tests":False,"hq_label_note":plan["hq_mapping"],
                "external_label_note":plan["external_mapping"],
                "note":"Fixed follow-up comparisons on previously exposed test sets. All seeds retained. Sample SD across seeds, not confidence intervals. HQ labels provisional; PartialSpoof class imbalance requires balanced accuracy, EER and partial localization metrics.",
                "datasets":results}
        atomic_json(out/"phase10c_test_summary.json",report)
    try:
        for name in DATASETS:
            new=run_dataset(root,name,rows[name],plan,old_plan,old_report["datasets"][name],get_predictor)
            results[name]=combine(name,new,old_report["datasets"][name],plan);save()
    finally:
        if predictor is not None:predictor.close()
    print("Phase 10C complete. Upload:",out/"phase10c_test_summary.json",flush=True)

if __name__=="__main__":main()
