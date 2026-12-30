"""Train one-change ablations on the exact Phase 6 expanded HQ experiment."""
from __future__ import annotations
import argparse,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from models.ablation_hybrid import AblationHybrid, VARIANTS, DESCRIPTIONS
from training.hybrid_data import CachedPilot,collate as hybrid_collate
from training.hybrid_selection import key_for
from training.expanded_selection import load_expanded,cache_path,atomic_json
from training.localization_loss import partial_localization_loss,BALANCED_BCE_WEIGHT,DICE_WEIGHT
from training.expanded_eval import evaluate,move,outputs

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
    model=AblationHybrid(variant).to(device)
    use_partial_loss=variant!="no_localization_loss"
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    scaler=torch.amp.GradScaler("cuda",enabled=True)
    collate=hybrid_collate
    train_ds=CachedPilot(sets["train"],cache); val_ds=CachedPilot(sets["validation"],cache)
    val=DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,num_workers=0,collate_fn=collate)
    pos=sum(r["utterance_label"] for r in sets["train"]); neg=len(sets["train"])-pos
    if not pos or not neg: raise ValueError("Both classes required")
    pw=torch.tensor(neg/pos,device=device)
    run={"fingerprint":plan["fingerprint"],"epochs":args.epochs,"seed":args.seed,
         "batch_size":args.batch_size,"accumulate":args.accumulate,"variant":variant,
         "criterion":"maximize partial-frame average precision; ties minimize original validation task loss",
         "lr":3e-4,"weight_decay":1e-4,
         "ablation_version":"one_factor_v1","description":DESCRIPTIONS[variant],
         "grl_enabled":variant!="no_grl",
         "loss_weights":{"original_task":1.0,"language":0.1,
                         "partial_balanced_bce":BALANCED_BCE_WEIGHT if use_partial_loss else 0.,
                         "partial_dice":DICE_WEIGHT if use_partial_loss else 0.}}
    ck=root/"checkpoints"/"ablation_hq"/variant; ck.mkdir(parents=True,exist_ok=True)
    out=root/"results"/"metrics"/"ablation_hq"/(variant+"_report.json")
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
                total=task+.1*F.cross_entropy(l.float(),b["language_id"])
                if use_partial_loss:
                    bal,dice,n=partial_localization_loss(f,b)
                    total=total+BALANCED_BCE_WEIGHT*bal+DICE_WEIGHT*dice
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
        if use_partial_loss and partial_clips==0: raise RuntimeError("No usable annotated partial clips")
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
    checkpoint(ck/"best.pt",{"model":best_state,"model_name":"AblationHybrid",
                            "epoch":best_epoch,"run":run,"encoder":encoder,"thresholds":final["thresholds"],
                            "validation_metrics":final,"hq_numeric_mapping_provisional":True})
    report={"status":"VALIDATION_COMPLETE","run":run,"history":history,
            "best_epoch":best_epoch,"selected_validation":final,"elapsed_this_run_seconds":round(time.time()-started,2)}
    atomic_json(out,report)
    del model,optimizer,scaler
    torch.cuda.empty_cache()
    return report

def compact(report):
    final=report["selected_validation"]; fixed=final["at_0_5"]; cal=final["at_calibrated_thresholds"]
    return {"best_epoch":report["best_epoch"],"utterance_auc":fixed["utterance"]["roc_auc"],
            "utterance_eer":fixed["utterance"]["eer"],"utterance_accuracy_0_5":fixed["utterance"]["accuracy"],
            "utterance_f1_0_5":fixed["utterance"]["f1"],
            "all_frame_f1_0_5":fixed["frame_all_annotated"]["f1"],
            "partial_frame_f1_0_5":fixed["frame_partial_only"]["f1"],
            "partial_frame_ap":fixed["partial_frame_average_precision"],
            "calibrated_partial_frame_f1":cal["frame_partial_only"]["f1"],
            "calibrated_utterance_accuracy":cal["utterance"]["accuracy"],
            "calibrated_genuine_frame_fpr":cal["frame_all_annotated"]["false_positive_rate"],
            "thresholds":final["thresholds"]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    args=p.parse_args(); root=args.root.resolve()
    if not torch.cuda.is_available(): raise SystemExit("CUDA unavailable")
    sets,plan,_=load_expanded(root)
    cache=cache_path(root,plan["fingerprint"])
    encoder=json.loads((cache/"complete.json").read_text(encoding="utf-8"))
    if (encoder.get("fingerprint")!=plan["fingerprint"] or encoder.get("count")!=plan["train_size"]+plan["validation_size"]
        or encoder.get("revision")!=plan["revision"]): raise RuntimeError("Incomplete or incompatible expanded feature cache")
    phase6=json.loads((root/"results"/"metrics"/"expanded_hq"/"expanded_hq_report.json").read_text(encoding="utf-8"))
    if phase6["status"]!="EXPANDED_VALIDATION_COMPLETE" or phase6["selection"]["fingerprint"]!=plan["fingerprint"]:
        raise RuntimeError("Phase 6 comparison is not complete or selection changed")
    if phase6["encoder"]!=encoder: raise RuntimeError("Feature cache metadata differs from Phase 6")
    if phase6.get("external_test_used") or phase6.get("hq_internal_test_used"):
        raise RuntimeError("Unexpected test usage in Phase 6")
    full=phase6["models"]["refined"]; base=phase6["models"]["baseline"]
    cfg=full["run"]
    for k in ("fingerprint","epochs","seed","batch_size","accumulate","lr","weight_decay","criterion"):
        if cfg[k]!=base["run"][k]: raise RuntimeError("Phase 6 control settings differ: "+k)
    if cfg["lr"]!=3e-4 or cfg["weight_decay"]!=1e-4 or cfg["loss_weights"]!={"original_task":1.0,"language":.1,"partial_balanced_bce":BALANCED_BCE_WEIGHT,"partial_dice":DICE_WEIGHT}:
        raise RuntimeError("Phase 6 objective/optimizer differs from this ablation")
    args.epochs=cfg["epochs"]; args.seed=cfg["seed"]; args.batch_size=cfg["batch_size"]; args.accumulate=cfg["accumulate"]
    for k,ref in (("baseline",base),("refined",full)):
        previous=torch.load(root/"checkpoints"/"expanded_hq"/k/"best.pt",map_location="cpu",weights_only=True)
        if previous["run"]!=ref["run"] or previous["epoch"]!=ref["best_epoch"] or previous["encoder"]!=encoder:
            raise RuntimeError("Phase 6 selected checkpoint differs from report: "+k)
        del previous
    out=root/"results"/"metrics"/"ablation_hq"/"ablation_hq_report.json"
    summaries={"baseline":compact(base),"complete_refined":compact(full)}
    reports={}
    result={"status":"IN_PROGRESS","selection":plan,"encoder":encoder,
            "same_train_validation_ids":True,"external_test_used":False,"hq_internal_test_used":False,
            "hq_numeric_mapping_provisional":True,"variants":DESCRIPTIONS,
            "checkpoint_selection":cfg["criterion"],
            "note":"Single-seed controlled ablations; all scored on expanded HQ validation, not independent testing. No test thresholds selected.",
            "metrics":summaries,"ablation_reports":reports}
    for variant in VARIANTS:
        print("\n=== Ablation:",variant,"===",flush=True)
        reports[variant]=experiment(root,sets,plan,cache,encoder,args,variant)
        summaries[variant]=compact(reports[variant])
        keys=("utterance_auc","utterance_eer","utterance_accuracy_0_5","partial_frame_f1_0_5","partial_frame_ap","calibrated_partial_frame_f1")
        summaries[variant]["difference_from_complete_refined"]={k:summaries[variant][k]-summaries["complete_refined"][k] for k in keys}
        atomic_json(out,result)
    result["status"]="ABLATIONS_VALIDATION_COMPLETE"
    atomic_json(out,result)
    print("Phase 7 complete:",out,flush=True)
if __name__=="__main__": main()
