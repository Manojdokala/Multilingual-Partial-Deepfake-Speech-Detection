"""Baseline pilot on HQ-MPSD only. External PartialSpoof data is never loaded here."""
from __future__ import annotations
import argparse
import csv
import json
import random
import time
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from models.logmel_tcn import LogMelTCN
from training.data import read_manifest,pilot_subset,group_counts,HQDataset,collate
from training.metrics import roc_metrics,binary_metrics

def loss_fn(frame,utt,batch,pos_weight):
    # Unknown or ambiguous native frame labels are ignored, not counted as genuine.
    valid=batch["valid"] & (batch["targets"]>=0)
    u=nn.functional.binary_cross_entropy_with_logits(utt.float(),batch["utterance"],pos_weight=pos_weight)
    f=nn.functional.binary_cross_entropy_with_logits(frame.float()[valid],batch["targets"][valid]) if valid.any() else frame.float().sum()*0
    return u+f, u.detach(),f.detach()

def to_gpu(batch,device):
    for k in ("mel","targets","valid","utterance"): batch[k]=batch[k].to(device)
    return batch

def evaluate(model,loader,device,pos_weight,amp):
    model.eval(); sums=[]; uy=[]; us=[]; fy=[]; fs=[]; partial_y=[]; partial_s=[]
    with torch.no_grad():
        for batch in loader:
            batch=to_gpu(batch,device)
            with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=amp):
                f,u=model(batch["mel"],batch["valid"]); loss,_,_=loss_fn(f,u,batch,pos_weight)
            sums.append(float(loss))
            prob=u.float().sigmoid().cpu().numpy(); truth=batch["utterance"].cpu().numpy()
            uy.extend(truth.tolist()); us.extend(prob.tolist())
            mask=batch["valid"] & (batch["targets"]>=0)
            fp=f.float().sigmoid()
            if mask.any():
                fy.extend(batch["targets"][mask].cpu().numpy().tolist()); fs.extend(fp[mask].cpu().numpy().tolist())
            for i,category in enumerate(batch["category"]):
                if category=="partial_fake" and mask[i].any():
                    partial_y.extend(batch["targets"][i][mask[i]].cpu().numpy().tolist())
                    partial_s.extend(fp[i][mask[i]].cpu().numpy().tolist())
    roc=roc_metrics(uy,us)
    return {"mean_batch_loss":float(np.mean(sums)),"utterance":{**roc,**binary_metrics(uy,us,.5)},
            "frame_all_annotated":binary_metrics(fy,fs,.5),
            "frame_partial_only":binary_metrics(partial_y,partial_s,.5)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(r"C:\4-2-SEMPROJECT"))
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--batch-size",type=int,default=2)
    p.add_argument("--accumulate",type=int,default=4)
    p.add_argument("--train-per-group",type=int,default=120)
    p.add_argument("--val-per-group",type=int,default=30)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    if min(args.epochs,args.batch_size,args.accumulate,args.train_per_group,args.val_per_group)<1:
        raise ValueError("positive training arguments required")
    root=args.root.resolve(); man=root/"Datasets"/"manifests_phase2_v2"
    if not torch.cuda.is_available(): raise SystemExit("CUDA unavailable. Run Setup_GPU.cmd and verify CUDA=True.")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device=torch.device("cuda")
    print("GPU:",torch.cuda.get_device_name(0),"Torch:",torch.__version__,flush=True)
    all_train=read_manifest(man/"train.jsonl","train"); all_val=read_manifest(man/"validation.jsonl","validation")
    for field in ("speaker_id","source_id"):
        if {r[field] for r in all_train}&{r[field] for r in all_val}: raise ValueError(f"{field} overlap: split leakage")
    tr=pilot_subset(all_train,args.train_per_group,args.seed)
    va=pilot_subset(all_val,args.val_per_group,args.seed+99)
    print("Pilot train:",len(tr),"validation:",len(va),flush=True)
    print("Pilot train categories:",group_counts(tr),flush=True)
    out=root/"results"/"metrics"/"baseline_pilot"; out.mkdir(parents=True,exist_ok=True)
    ck=root/"checkpoints"/"baseline_pilot"; ck.mkdir(parents=True,exist_ok=True)
    train=DataLoader(HQDataset(root,tr),batch_size=args.batch_size,shuffle=True,num_workers=0,collate_fn=collate)
    val=DataLoader(HQDataset(root,va),batch_size=args.batch_size,shuffle=False,num_workers=0,collate_fn=collate)
    model=LogMelTCN().to(device); opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    amp=True; scaler=torch.amp.GradScaler("cuda",enabled=amp)
    pos=sum(r["utterance_label"] for r in tr); neg=len(tr)-pos
    if pos==0 or neg==0: raise ValueError("Both classes required")
    pw=torch.tensor(neg/pos,device=device)
    # Immediate preflight: validates actual audio decoder, features, masks and GPU forward/backward.
    b=to_gpu(next(iter(train)),device)
    with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=amp):
        f,u=model(b["mel"],b["valid"]); l,_,_=loss_fn(f,u,b,pw)
    if not torch.isfinite(l): raise RuntimeError("non-finite preflight loss")
    scaler.scale(l).backward(); opt.zero_grad(set_to_none=True)
    print("GPU/audio/model preflight passed.",flush=True)
    history=[]; best=float("inf"); start=time.time()
    with (out/"pilot_ids.json").open("w",encoding="utf-8") as h:
        json.dump({"train":[r["utterance_id"] for r in tr],"validation":[r["utterance_id"] for r in va]},h)
    for ep in range(1,args.epochs+1):
        model.train(); opt.zero_grad(set_to_none=True); running=0.0
        for i,b in enumerate(train,1):
            b=to_gpu(b,device)
            with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=amp):
                f,u=model(b["mel"],b["valid"]); loss,_,_=loss_fn(f,u,b,pw)
            if not torch.isfinite(loss): raise RuntimeError("non-finite training loss")
            # Scale by actual number of batches in the last accumulation group.
            group_start=((i-1)//args.accumulate)*args.accumulate
            group_size=min(args.accumulate,len(train)-group_start)
            scaler.scale(loss/group_size).backward()
            if i%args.accumulate==0 or i==len(train):
                scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(),5.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            running+=float(loss.detach())
            if i%50==0 or i==len(train):
                print(f"Epoch {ep}/{args.epochs}: {i}/{len(train)} batches | mean loss {running/i:.4f}",flush=True)
        val_metrics=evaluate(model,val,device,pw,amp)
        rec={"epoch":ep,"train_mean_loss":running/len(train),"validation":val_metrics}
        history.append(rec); print(json.dumps(rec,indent=2),flush=True)
        if val_metrics["mean_batch_loss"]<best:
            best=val_metrics["mean_batch_loss"]
            torch.save({"model":model.state_dict(),"epoch":ep,"model_name":"LogMelTCN",
                        "validation_metrics":val_metrics,"seed":args.seed,
                        "pos_weight":float(pw),"label_mapping":"HQ numeric mapping provisional"},
                       ck/"best.pt")
        report={"status":"PILOT_ONLY","model":"fixed-scale LogMelTCN",
                "explanation":"Deterministic group-balanced capped HQ-MPSD pilot; not final performance.",
                "train_size":len(tr),"validation_size":len(va),"train_groups":group_counts(tr),
                "validation_groups":group_counts(va),"seed":args.seed,
                "external_test_used":False,"hq_numeric_mapping_provisional":True,
                "elapsed_seconds":round(time.time()-start,2),"history":history}
        (out/"baseline_pilot_report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
        torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"scaler":scaler.state_dict(),"epoch":ep},ck/"last.pt")
    print("Pilot complete. Report:",out/"baseline_pilot_report.json",flush=True)
if __name__=="__main__": main()
