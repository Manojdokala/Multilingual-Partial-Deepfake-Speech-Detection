"""Train the proposed adaptive hybrid on the exact Phase 3 pilot (HQ-MPSD only)."""
from __future__ import annotations
import argparse
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from models.adaptive_hybrid import AdaptiveHybrid
from training.hybrid_selection import load_pilot,group_counts,CACHE_VERSION
from training.hybrid_data import CachedPilot,collate
from training.metrics import roc_metrics,binary_metrics

def move(b,device):
    for k in ("ssl","mel","acoustic","targets","valid","utterance","language_id"):
        b[k]=b[k].to(device)
    return b

def task_losses(frame,utt,b,pw):
    valid=b["valid"] & (b["targets"]>=0)
    u=F.binary_cross_entropy_with_logits(utt.float(),b["utterance"],pos_weight=pw)
    f=F.binary_cross_entropy_with_logits(frame.float()[valid],b["targets"][valid]) if valid.any() else frame.float().sum()*0
    return u+f,u,f

def evaluate(model,loader,device,pw,amp):
    model.eval(); losses=[]; uy=[]; us=[]; fy=[]; fs=[]; partial_y=[]; partial_s=[]
    gate_sum=0.; scale_sum=np.zeros(3); nframes=0; lang_hits=0; nlang=0
    with torch.no_grad():
        for b in loader:
            b=move(b,device)
            with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=amp):
                f,u,lang,fg,tg=model(b["ssl"],b["mel"],b["acoustic"],b["valid"],0.)
                task,_,_=task_losses(f,u,b,pw)
            losses.append(float(task))
            prob=u.float().sigmoid().cpu().numpy()
            uy.extend(b["utterance"].cpu().numpy().tolist()); us.extend(prob.tolist())
            mask=b["valid"] & (b["targets"]>=0)
            fp=f.float().sigmoid()
            if mask.any():
                fy.extend(b["targets"][mask].cpu().numpy().tolist()); fs.extend(fp[mask].cpu().numpy().tolist())
            for i,category in enumerate(b["category"]):
                if category=="partial_fake" and mask[i].any():
                    partial_y.extend(b["targets"][i][mask[i]].cpu().numpy().tolist())
                    partial_s.extend(fp[i][mask[i]].cpu().numpy().tolist())
            gate_sum+=float(fg[b["valid"]].float().sum())
            scale_sum+=tg[b["valid"]].float().sum(0).cpu().numpy()
            nframes+=int(b["valid"].sum())
            lang_hits+=int((lang.argmax(-1)==b["language_id"]).sum()); nlang+=len(b["language_id"])
    roc=roc_metrics(uy,us)
    return {"mean_batch_loss":float(np.mean(losses)),"utterance":{**roc,**binary_metrics(uy,us,.5)},
            "frame_all_annotated":binary_metrics(fy,fs,.5),
            "frame_partial_only":binary_metrics(partial_y,partial_s,.5),
            "language_head_accuracy":lang_hits/max(nlang,1),
            "gate_diagnostics":{"mean_xlsr_weight":gate_sum/max(nframes,1),
                                "mean_temporal_weights_3_9_33":(scale_sum/max(nframes,1)).tolist()}}

def comparison(root,history):
    base=json.loads((root/"results"/"metrics"/"baseline_pilot"/"baseline_pilot_report.json").read_text(encoding="utf-8"))
    b=min(base["history"],key=lambda h:h["validation"]["mean_batch_loss"])
    h=min(history,key=lambda h:h["validation"]["mean_batch_loss"])
    def flat(x):
        v=x["validation"]; u=v["utterance"]
        return {"epoch":x["epoch"],"roc_auc":u["roc_auc"],"eer":u["eer"],"accuracy":u["accuracy"],
                "utterance_f1":u["f1"],"frame_f1":v["frame_all_annotated"]["f1"],
                "partial_frame_f1":v["frame_partial_only"]["f1"]}
    return {"selection":"minimum validation task loss; utterance/frame metrics at 0.5 unless EER/ROC-AUC",
            "baseline":flat(b),"proposed":flat(h)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(r"C:\4-2-SEMPROJECT"))
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--batch-size",type=int,default=2)
    p.add_argument("--accumulate",type=int,default=4)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    if min(args.epochs,args.batch_size,args.accumulate)<1: raise ValueError("Positive hyperparameters required")
    root=args.root.resolve()
    if not torch.cuda.is_available(): raise SystemExit("CUDA unavailable. Activate the working Phase 3 GPU environment.")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    pilot,fingerprint=load_pilot(root)
    cache=root/"features"/CACHE_VERSION/fingerprint
    info=json.loads((cache/"complete.json").read_text(encoding="utf-8"))
    tr=pilot["train"]; va=pilot["validation"]
    if info.get("fingerprint")!=fingerprint or info.get("count")!=len(tr)+len(va):
        raise RuntimeError("Incomplete or incompatible pilot cache")
    set_train=CachedPilot(tr,cache); set_val=CachedPilot(va,cache)
    train=DataLoader(set_train,batch_size=args.batch_size,shuffle=True,num_workers=0,collate_fn=collate)
    val=DataLoader(set_val,batch_size=args.batch_size,shuffle=False,num_workers=0,collate_fn=collate)
    out=root/"results"/"metrics"/"hybrid_pilot"; out.mkdir(parents=True,exist_ok=True)
    ck=root/"checkpoints"/"hybrid_pilot"; ck.mkdir(parents=True,exist_ok=True)
    device=torch.device("cuda"); amp=True
    model=AdaptiveHybrid().to(device); opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    pos=sum(r["utterance_label"] for r in tr); neg=len(tr)-pos
    if not pos or not neg: raise ValueError("Both classes required")
    pw=torch.tensor(neg/pos,device=device)
    print("GPU:",torch.cuda.get_device_name(0),"| exact baseline train:",len(tr),"validation:",len(va),flush=True)
    print("Trainable parameters:",sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)
    # Validate the real cache, padding, masked frame loss, gates and gradient path.
    b=move(next(iter(train)),device)
    with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=amp):
        f,u,lang,fg,tg=model(b["ssl"],b["mel"],b["acoustic"],b["valid"],.3)
        task,_,_=task_losses(f,u,b,pw)
        total=task+.1*F.cross_entropy(lang.float(),b["language_id"])
    if not torch.isfinite(total) or f.shape!=b["targets"].shape:
        raise RuntimeError("Nonfinite or shape mismatch in preflight")
    scaler.scale(total).backward(); opt.zero_grad(set_to_none=True)
    print("Hybrid GPU preflight passed.",flush=True)
    history=[]; best=float("inf"); start=time.time()
    for ep in range(1,args.epochs+1):
        model.train(); opt.zero_grad(set_to_none=True)
        running=0.; running_task=0.; running_lang=0.
        for i,b in enumerate(train,1):
            b=move(b,device)
            progress=((ep-1)*len(train)+i)/(args.epochs*len(train))
            grl=2/(1+math.exp(-6*progress))-1
            with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=amp):
                f,u,lang,_,_=model(b["ssl"],b["mel"],b["acoustic"],b["valid"],grl)
                task,_,_=task_losses(f,u,b,pw)
                lang_loss=F.cross_entropy(lang.float(),b["language_id"])
                total=task+.1*lang_loss
            if not torch.isfinite(total): raise RuntimeError("Non-finite hybrid loss")
            group_start=((i-1)//args.accumulate)*args.accumulate
            group_size=min(args.accumulate,len(train)-group_start)
            scaler.scale(total/group_size).backward()
            if i%args.accumulate==0 or i==len(train):
                scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(),5.)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            running+=float(total.detach()); running_task+=float(task.detach()); running_lang+=float(lang_loss.detach())
            if i%50==0 or i==len(train):
                print(f"Epoch {ep}/{args.epochs} | {i}/{len(train)} batches | task loss {running_task/i:.4f}",flush=True)
        metrics=evaluate(model,val,device,pw,amp)
        rec={"epoch":ep,"train_mean_loss":running/len(train),"train_mean_task_loss":running_task/len(train),
             "train_mean_language_loss":running_lang/len(train),"validation":metrics}
        history.append(rec); print(json.dumps(rec,indent=2),flush=True)
        if metrics["mean_batch_loss"]<best:
            best=metrics["mean_batch_loss"]
            torch.save({"model":model.state_dict(),"epoch":ep,"model_name":"AdaptiveHybrid",
                        "encoder":info,"validation_metrics":metrics,"seed":args.seed,"pos_weight":float(pw),
                        "label_mapping":"HQ numeric mapping provisional","threshold_note":"validation pilot only"},
                       ck/"best.pt")
        report={"status":"PILOT_ONLY","model":"XLS-R + acoustic-aware CNN fusion + adaptive temporal contexts + GRL",
                "train_size":len(tr),"validation_size":len(va),"train_groups":group_counts(tr),
                "validation_groups":group_counts(va),"same_baseline_ids":True,"seed":args.seed,
                "external_test_used":False,"hq_numeric_mapping_provisional":True,
                "encoder":info,"elapsed_training_seconds":round(time.time()-start,2),"history":history,
                "pilot_comparison":comparison(root,history)}
        (out/"hybrid_pilot_report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
        torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"scaler":scaler.state_dict(),"epoch":ep},ck/"last.pt")
    print("Pilot complete:",out/"hybrid_pilot_report.json",flush=True)
if __name__=="__main__": main()
