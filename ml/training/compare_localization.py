"""Re-score the three selected HQ validation checkpoints at 0.5 and calibrated thresholds."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from training.data import HQDataset, collate as baseline_collate
from models.logmel_tcn import LogMelTCN
from models.adaptive_hybrid import AdaptiveHybrid
from training.hybrid_data import CachedPilot, collate as hybrid_collate
from training.hybrid_selection import load_pilot, CACHE_VERSION
from training.metrics import binary_metrics, roc_metrics
from training.localization_metrics import score_curve

def load_model(root, name, device, fingerprint):
    baseline = name == "baseline_pilot"
    model = (LogMelTCN() if baseline else AdaptiveHybrid()).to(device)
    path = root/"checkpoints"/name/"best.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not baseline and checkpoint["encoder"]["fingerprint"] != fingerprint:
        raise RuntimeError("Incompatible model and feature cache: " + name)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval(), int(checkpoint["epoch"])

@torch.no_grad()
def collect_scores(model, loader, device, baseline):
    ids, uy, us, fy, fs, py, ps = [], [], [], [], [], [], []
    by_clip = []
    for b in loader:
        for k in ("mel","targets","valid","utterance"):
            b[k] = b[k].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type=="cuda"):
            if baseline:
                f,u = model(b["mel"],b["valid"])
            else:
                f,u,*_ = model(b["ssl"].to(device), b["mel"], b["acoustic"].to(device),b["valid"],0.)
        mask = b["valid"] & (b["targets"]>=0)
        fp = f.float().sigmoid()
        ids.extend(b["id"])
        uy.extend(b["utterance"].cpu().tolist())
        us.extend(u.float().sigmoid().cpu().tolist())
        for i, category in enumerate(b["category"]):
            y=b["targets"][i][mask[i]].cpu().numpy()
            s=fp[i][mask[i]].cpu().numpy()
            fy.extend(y.tolist()); fs.extend(s.tolist())
            # Verify the same exact per-clip target sequence across all models.
            valid_targets=b["targets"][i][b["valid"][i]].cpu().numpy()
            by_clip.append(valid_targets)
            if category=="partial_fake":
                py.extend(y.tolist()); ps.extend(s.tolist())
    return {"ids":ids,"uy":uy,"us":us,"fy":fy,"fs":fs,"py":py,"ps":ps,"targets_by_clip":by_clip}

def verify_same_targets(reference, scores):
    if reference["ids"] != scores["ids"] or reference["uy"] != scores["uy"]:
        raise RuntimeError("Validation IDs or utterance targets do not match")
    if len(reference["targets_by_clip"]) != len(scores["targets_by_clip"]):
        raise RuntimeError("Validation clip counts differ")
    for clip_id, a, b in zip(scores["ids"],reference["targets_by_clip"],scores["targets_by_clip"]):
        if not np.array_equal(a,b):
            raise RuntimeError(f"Different frame targets for {clip_id}; cannot make an aligned comparison")

def compare(root, device, batch_size=2, refined_name="localization_pilot"):
    pilot, fp = load_pilot(root)
    rows = pilot["validation"]
    cache=root/"features"/CACHE_VERSION/fp
    complete=json.loads((cache/"complete.json").read_text(encoding="utf-8"))
    if complete.get("fingerprint") != fp or complete.get("count") != len(rows)+len(pilot["train"]):
        raise RuntimeError("Feature cache is not complete")
    expected_ids=[r["utterance_id"] for r in rows]
    summary={}; reference=None
    for name in ("baseline_pilot","hybrid_pilot",refined_name):
        baseline=name=="baseline_pilot"
        model,epoch=load_model(root,name,device,fp)
        ds=HQDataset(root,rows) if baseline else CachedPilot(rows,cache)
        loader=DataLoader(ds,batch_size=batch_size,shuffle=False,num_workers=0,
                          collate_fn=baseline_collate if baseline else hybrid_collate)
        print("Re-scoring",name,"selected epoch",epoch,flush=True)
        scores=collect_scores(model,loader,device,baseline)
        if scores["ids"] != expected_ids: raise RuntimeError("Validation order changed")
        if reference is None: reference=scores
        else: verify_same_targets(reference,scores)
        if not all(np.isfinite(scores[k]).all() for k in ("us","fs","ps")):
            raise RuntimeError("Non-finite prediction scores")
        curve=score_curve(scores["py"],scores["ps"])
        threshold=curve["threshold"]
        summary[name]={
            "epoch":epoch,
            "utterance_at_0_5":{**roc_metrics(scores["uy"],scores["us"]),
                                **binary_metrics(scores["uy"],scores["us"],.5)},
            "partial_frames_at_0_5":binary_metrics(scores["py"],scores["ps"],.5),
            "all_annotated_frames_at_0_5":binary_metrics(scores["fy"],scores["fs"],.5),
            "partial_frame_average_precision":curve["average_precision"],
            "partial_frame_positive_prevalence":curve["positive_prevalence"],
            "validation_selected_partial_frame_threshold":threshold,
            "partial_frames_at_calibrated_threshold":binary_metrics(scores["py"],scores["ps"],threshold),
            "all_annotated_frames_at_calibrated_threshold":binary_metrics(scores["fy"],scores["fs"],threshold),
        }
        del model,loader,ds
        torch.cuda.empty_cache()
    return {"status":"VALIDATION_ONLY","identical_frame_targets_verified":True,
            "threshold_selection":"Each selected checkpoint: maximize positive-class frame F1 on annotated HQ validation partials, ties select higher threshold. Same-split calibrated F1 is optimistic, not independent test performance.",
            "external_test_used":False,"models":summary}
