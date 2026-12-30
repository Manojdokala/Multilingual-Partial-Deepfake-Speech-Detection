"""Read-only verification and three-seed validation summary for Phase 10B."""
from __future__ import annotations
import math,statistics
from pathlib import Path
from phase10_control.protocol import read_json,file_hash,EXPECTED,EXPECTED_PLAN,REQUIRED_OBJECTIVE
SEEDS=(42,43,44)
VARIANTS=("logmel_baseline","complete_refined","xlsr_only_control")
CONTROL_HASH="99f92496cee3c275c2d5e7e3daa321361c47bbb4be6c240c4e33f43c22517c65"
VERSION="phase10b_three_seed_v1"
METRICS=("utterance_auc","utterance_eer","utterance_accuracy_0_5","utterance_f1_0_5",
         "all_frame_f1_0_5","partial_frame_f1_0_5","partial_frame_ap",
         "calibrated_partial_frame_f1","calibrated_utterance_accuracy","calibrated_genuine_frame_fpr")

def summarize_model(by_seed):
    result={}
    for metric in METRICS:
        vals=[float(by_seed[s][metric]) for s in sorted(by_seed)]
        if any(not math.isfinite(v) or not 0<=v<=1 for v in vals):
            raise ValueError("Metric outside 0..1: "+metric)
        result[metric]={"mean":statistics.mean(vals),"sample_std":statistics.stdev(vals) if len(vals)>1 else None,"n":len(vals)}
    return result

def paired_differences(a,b):
    seeds=sorted(set(a)&set(b))
    result={}
    for metric in METRICS:
        vals=[float(a[s][metric])-float(b[s][metric]) for s in seeds]
        result[metric]={"mean_difference":statistics.mean(vals),"sample_std":statistics.stdev(vals) if len(vals)>1 else None,
                        "paired_seeds":seeds}
    return result

def verify_phase10a(root,selection,encoder,original,compact):
    root=Path(root)
    folder=root/"results/metrics/phase10"
    a=read_json(folder/"phase10a_validation_comparison.json")
    r=read_json(folder/"ssl_only_seed42_report.json")
    if (a["status"]!="PHASE10A_VALIDATION_COMPLETE" or r["status"]!="VALIDATION_COMPLETE"
        or a["selection"]!=selection or a["encoder"]!=encoder or a["run"]!=r["run"]):
        raise RuntimeError("Phase 10A comparison/checkpoint report changed.")
    if a["hq_internal_test_used"] or a["partialspoof_test_used"]:
        raise RuntimeError("Phase 10A was not a validation-only run.")
    if r["run"]["original_plan"]!=EXPECTED_PLAN or r["run"]["original_checkpoint_hashes"]!=original or r["run"]["loss_weights"]!=REQUIRED_OBJECTIVE:
        raise RuntimeError("Phase 10A source protocol changed.")
    if any(r["run"][k]!=v for k,v in EXPECTED.items()):
        raise RuntimeError("Phase 10A optimizer/settings changed.")
    p=root/"checkpoints/phase10/ssl_only_seed42/best.pt"
    if file_hash(p)!=CONTROL_HASH or a["ssl_control_checkpoint_sha256"]!=CONTROL_HASH or r["best_checkpoint_sha256"]!=CONTROL_HASH:
        raise RuntimeError("Phase 10A weights do not match the checkpoint fingerprint you supplied.")
    if compact(r)!=a["models"]["xlsr_only_control"]:
        raise RuntimeError("Phase 10A metrics differ between reports.")
    # Require the exact prior Phase 10A implementation and verified project source.
    package=Path(__file__).resolve().parent
    for key,sha in r["run"]["source_sha256"].items():
        normalized=key.replace("\\","/")
        path=(package/normalized) if normalized in {"model.py","protocol.py","train.py"} else root/normalized
        if file_hash(path)!=sha:
            raise RuntimeError("Code has changed since Phase 10A: "+key)
    return a,r
