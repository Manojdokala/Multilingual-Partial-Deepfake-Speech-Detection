"""Train baseline and refined hybrid from scratch on identical expanded HQ-only clips."""
from __future__ import annotations
import argparse,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from models.adaptive_hybrid import AdaptiveHybrid
from models.logmel_tcn import LogMelTCN
from training.data import collate as baseline_collate
from training.hybrid_data import CachedPilot,collate as hybrid_collate
from training.hybrid_selection import key_for
from training.expanded_selection import load_expanded,cache_path,atomic_json
from training.localization_loss import partial_localization_loss,BALANCED_BCE_WEIGHT,DICE_WEIGHT
from training.expanded_eval import evaluate,move,outputs

class BaselineCache(Dataset):
    def __init__(self,rows,cache): self.rows=rows; self.cache=Path(cache)
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with np.load(self.cache/(key_for(r)+".npz"),allow_pickle=False) as z:
            mel=torch.from_numpy(z["mel"].astype("float32").T.copy())
            target=torch.from_numpy(z["targets"].astype("float32"))
        if mel.shape!=(64,len(target)): raise ValueError("Invalid cache dimensions")
        return {"mel":mel,"targets":target,"utterance":float(r["utterance_label"]),
                "id":r["utterance_id"],"language":r["language"],"category":r["category"]}

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def task_loss(frame,utt,b,pw):
    valid=b["valid"]&(b["targets"]>=0)
    u=F.binary_cross_entropy_with_logits(utt.float(),b["utterance"],pos_weight=pw)
    f=F.binary_cross_entropy_with_logits(frame.float()[valid],b["targets"][valid]) if valid.any() else frame.float().sum()*0
    return u+f

def checkpoint(path,value):
    tmp=path.with_suffix(path.suffix+".tmp")
    torch.save(value,tmp); tmp.replace(path)

def cpu_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def experiment(root,sets,plan,cache,encoder,args,variant):
    device=torch.device("cuda")
    seed_all(args.seed)
    model=(LogMelTCN() if variant=="baseline" else AdaptiveHybrid()).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    scaler=torch.amp.GradScaler("cuda",enabled=True)
    cls,collate=(BaselineCache,baseline_collate) if variant=="baseline" else (CachedPilot,hybrid_collate)
    train_ds=cls(sets["train"],cache); val_ds=cls(sets["validation"],cache)
    val=DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,num_workers=0,collate_fn=collate)
    pos=sum(r["utterance_label"] for r in sets["train"]); neg=len(sets["train"])-pos
    if not pos or not neg: raise ValueError("Both classes required")
    pw=torch.tensor(neg/pos,device=device)
    run={"fingerprint":plan["fingerprint"],"epochs":args.epochs,"seed":args.seed,
         "batch_size":args.batch_size,"accumulate":args.accumulate,"variant":variant,
         "criterion":"maximize partial-frame average precision; ties minimize original validation task loss",
         "lr":3e-4,"weight_decay":1e-4,
         "loss_weights":{"original_task":1.0,"language":0.1 if variant=="refined" else 0.,
                         "partial_balanced_bce":BALANCED_BCE_WEIGHT if variant=="refined" else 0.,
                         "partial_dice":DICE_WEIGHT if variant=="refined" else 0.}}
    ck=root/"checkpoints"/"expanded_hq"/variant; ck.mkdir(parents=True,exist_ok=True)
    out=root/"results"/"metrics"/"expanded_hq"/(variant+"_report.json")
    last=ck/"last.pt"
    history=[]; best_state=None; best_key=(-float("inf"),-float("inf")); best_epoch=0
    if last.exists():
        state=torch.load(last,map_location="cpu",weights_only=True)
        if state["run"]!=run: raise RuntimeError(f"{variant} previous run settings changed. Preserve existing run before changing settings.")
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"]); history=state["history"]
        best_state=state["best_model"]; best_key=tuple(state["best_key"]); best_epoch=state["best_epoch"]
        print(f"Resuming {variant}: {len(history)}/{args.epochs} completed epochs",flush=True)
        del state
    else:
        print(f"Training {variant} from scratch: {sum(p.numel() for p in model.parameters())} parameters",flush=True)
    started=time.time()
    for epoch in range(len(history)+1,args.epochs+1):
        # Re-seed each epoch, allowing repeatable epoch-level restart after shutdown.
        seed_all(args.seed+epoch)
        generator=torch.Generator().manual_seed(args.seed+epoch)
        train=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,num_workers=0,
                         collate_fn=collate,generator=generator)
        model.train(); optimizer.zero_grad(set_to_none=True)
        running=0.; partial_clips=0; start=time.time()
        for i,b in enumerate(train,1):
            b=move(b,device)
            progress=((epoch-1)*len(train)+i)/(args.epochs*len(train))
            grl=2/(1+math.exp(-6*progress))-1
            with torch.autocast(device_type="cuda",dtype=torch.float16):
                f,u,l=outputs(model,b,variant,grl)
                task=task_loss(f,u,b,pw)
                total=task
                if variant=="refined":
                    bal,dice,n=partial_localization_loss(f,b)
                    total=task+.1*F.cross_entropy(l.float(),b["language_id"])+BALANCED_BCE_WEIGHT*bal+DICE_WEIGHT*dice
                    partial_clips+=n
            if not torch.isfinite(total): raise RuntimeError("Nonfinite training loss")
            group_start=((i-1)//args.accumulate)*args.accumulate
            group_size=min(args.accumulate,len(train)-group_start)
            scaler.scale(total/group_size).backward()
            if i%args.accumulate==0 or i==len(train):
                scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(),5.)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
            running+=float(total.detach())
            if i%100==0 or i==len(train):
                print(f"{variant} Epoch {epoch}/{args.epochs} {i}/{len(train)} batches | loss {running/i:.4f}",flush=True)
        if variant=="refined" and partial_clips==0: raise RuntimeError("No usable annotated partial clips")
        metrics=evaluate(model,val,device,variant,task_loss,pw)
        rec={"epoch":epoch,"train_mean_loss":running/len(train),"trained_annotated_partial_clips":partial_clips,
             "elapsed_seconds":round(time.time()-start,2),"validation":metrics}
        history.append(rec)
        key=(metrics["at_0_5"]["partial_frame_average_precision"],-metrics["mean_batch_task_loss"])
        if key>best_key:
            best_key=key; best_epoch=epoch; best_state=cpu_state(model)
        checkpoint(last,{"run":run,"model":cpu_state(model),"optimizer":optimizer.state_dict(),
                         "scaler":scaler.state_dict(),"history":history,"best_model":best_state,
                         "best_key":list(best_key),"best_epoch":best_epoch})
        atomic_json(out,{"status":"TRAINING","run":run,"history":history,"best_epoch":best_epoch})
        print(json.dumps(rec,indent=2),flush=True)
    if best_state is None: raise RuntimeError("No selected checkpoint")
    model.load_state_dict(best_state)
    final=evaluate(model,val,device,variant,task_loss,pw,calibrate=True)
    checkpoint(ck/"best.pt",{"model":best_state,"model_name":"LogMelTCN" if variant=="baseline" else "AdaptiveHybrid",
                            "epoch":best_epoch,"run":run,"encoder":encoder,"thresholds":final["thresholds"],
                            "validation_metrics":final,"hq_numeric_mapping_provisional":True})
    report={"status":"VALIDATION_COMPLETE","run":run,"history":history,
            "best_epoch":best_epoch,"selected_validation":final,"elapsed_this_run_seconds":round(time.time()-started,2)}
    atomic_json(out,report)
    del model,optimizer,scaler
    torch.cuda.empty_cache()
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--batch-size",type=int,default=2)
    p.add_argument("--accumulate",type=int,default=4)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args(); root=args.root.resolve()
    if min(args.epochs,args.batch_size,args.accumulate)<1: raise ValueError("Positive hyperparameters required")
    if not torch.cuda.is_available(): raise SystemExit("CUDA unavailable")
    sets,plan,_=load_expanded(root)
    cache=cache_path(root,plan["fingerprint"])
    encoder=json.loads((cache/"complete.json").read_text(encoding="utf-8"))
    if (encoder.get("fingerprint")!=plan["fingerprint"] or encoder.get("count")!=plan["train_size"]+plan["validation_size"]
        or encoder.get("revision")!=plan["revision"]): raise RuntimeError("Incomplete or incompatible expanded feature cache")
    reports={}
    for variant in ("baseline","refined"):
        reports[variant]=experiment(root,sets,plan,cache,encoder,args,variant)
    report={"status":"EXPANDED_VALIDATION_COMPLETE","selection":plan,"encoder":encoder,
            "same_train_validation_ids":True,"external_test_used":False,"hq_internal_test_used":False,
            "hq_numeric_mapping_provisional":True,
            "notes":"Validation checkpoints selected by partial-frame AP. Thresholds fitted only to HQ validation; no independent test performance. Shared float16 log-mel cache used by both models.",
            "models":reports}
    path=root/"results"/"metrics"/"expanded_hq"/"expanded_hq_report.json"
    atomic_json(path,report)
    print("Phase 6 complete:",path,flush=True)
if __name__=="__main__": main()
