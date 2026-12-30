"""Shared evaluation for expanded experiments; thresholds are selected only on HQ validation."""
import numpy as np
import torch
from training.metrics import binary_metrics,roc_metrics
from training.localization_metrics import score_curve

def move(batch,device):
    for k,v in batch.items():
        if torch.is_tensor(v): batch[k]=v.to(device)
    return batch

def outputs(model,batch,variant,grl=0.):
    if variant=="baseline":
        f,u=model(batch["mel"],batch["valid"])
        return f,u,None
    f,u,l,*_=model(batch["ssl"],batch["mel"],batch["acoustic"],batch["valid"],grl)
    return f,u,l

def bucket():
    return {k:[] for k in ("uy","us","fy","fs","py","ps")}

def append(group,yu,su,yf,sf,partial):
    group["uy"].append(yu); group["us"].append(su)
    group["fy"].append(yf); group["fs"].append(sf)
    if partial:
        group["py"].append(yf); group["ps"].append(sf)

def flatten(x):
    return {k:(np.asarray(v) if k in ("uy","us") else np.concatenate(v) if len(v) else np.empty(0))
            for k,v in x.items()}

def curve(y,s):
    if not len(y) or not 0<np.sum(y)<len(y): return None
    return score_curve(y,s)

def describe(b,threshold=.5,utt_threshold=.5):
    u={**roc_metrics(b["uy"],b["us"]),**binary_metrics(b["uy"],b["us"],utt_threshold)}
    partial=curve(b["py"],b["ps"])
    all_curve=curve(b["fy"],b["fs"])
    frames=binary_metrics(b["fy"],b["fs"],threshold)
    if frames["n"]:
        frames["false_positive_rate"]=frames["fp"]/max(1,frames["fp"]+frames["tn"])
    return {"utterance":u,"frame_all_annotated":frames,
            "frame_partial_only":binary_metrics(b["py"],b["ps"],threshold),
            "partial_frame_average_precision":None if partial is None else partial["average_precision"],
            "all_frame_average_precision":None if all_curve is None else all_curve["average_precision"]}

@torch.no_grad()
def evaluate(model,loader,device,variant,loss_function,pw,calibrate=False):
    model.eval(); losses=[]; main=bucket(); langs={}; cats={}
    for b in loader:
        b=move(b,device)
        with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=device.type=="cuda"):
            f,u,_=outputs(model,b,variant)
            loss=loss_function(f,u,b,pw)
        losses.append(float(loss))
        yp=b["utterance"].cpu().numpy(); up=u.float().sigmoid().cpu().numpy()
        targets=b["targets"].cpu().numpy(); mask=(b["valid"]&(b["targets"]>=0)).cpu().numpy()
        fp=f.float().sigmoid().cpu().numpy()
        for i,cat in enumerate(b["category"]):
            yf=targets[i][mask[i]]; sf=fp[i][mask[i]]
            append(main,float(yp[i]),float(up[i]),yf,sf,cat=="partial_fake")
            if calibrate:
                append(langs.setdefault(b["language"][i],bucket()),float(yp[i]),float(up[i]),yf,sf,cat=="partial_fake")
                cats.setdefault(cat,[[],[]]); cats[cat][0].append(float(yp[i])); cats[cat][1].append(float(up[i]))
    main=flatten(main)
    if not all(np.isfinite(main[k]).all() for k in ("us","fs","ps")):
        raise RuntimeError("Nonfinite validation scores")
    fixed=describe(main)
    if fixed["partial_frame_average_precision"] is None:
        raise RuntimeError("Validation partial annotations missing a class")
    result={"mean_batch_task_loss":float(np.mean(losses)),"at_0_5":fixed}
    if calibrate:
        c=score_curve(main["py"],main["ps"])
        threshold=c["threshold"]
        ut=roc_metrics(main["uy"],main["us"])["eer_threshold"]
        calibrated=describe(main,threshold,ut)
        result.update({
            "thresholds":{"utterance_eer":ut,"partial_frame_max_f1":threshold},
            "threshold_note":"Frozen from expanded HQ validation only. Same-split threshold metrics are optimistic.",
            "partial_positive_prevalence":c["positive_prevalence"],
            "partial_all_positive_f1":2*c["positive_prevalence"]/(1+c["positive_prevalence"]),
            "at_calibrated_thresholds":calibrated,
            "per_language_at_0_5":{k:describe(flatten(v)) for k,v in langs.items()},
            "per_language_at_calibrated_thresholds":{k:describe(flatten(v),threshold,ut) for k,v in langs.items()},
            "utterance_per_category_at_0_5":{k:binary_metrics(y,s,.5) for k,(y,s) in cats.items()},
        })
    return result
