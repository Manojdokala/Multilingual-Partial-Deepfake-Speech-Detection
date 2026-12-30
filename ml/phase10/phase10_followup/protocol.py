"""Lock the follow-up test experiment without editing the original Phase 8 plan."""
from __future__ import annotations
import math,statistics
from pathlib import Path
from evaluation.independent_plan import load_plan,digest,file_hash
from training.expanded_selection import atomic_json
from phase10_control.protocol import read_json,EXPECTED_PLAN,EXPECTED_SELECTION
from phase10_control.repeat_protocol import VARIANTS,SEEDS,VERSION,summarize_model,paired_differences

TEST_VERSION="phase10c_followup_v1"
PACKAGE=Path(__file__).resolve().parent
NEW_ORDER=("xlsr_only_control_seed42","logmel_baseline_seed43","complete_refined_seed43","xlsr_only_control_seed43",
           "logmel_baseline_seed44","complete_refined_seed44","xlsr_only_control_seed44")
OLD_ALIASES={"logmel_baseline_seed42":"baseline","complete_refined_seed42":"complete_refined"}
DATASETS=("hq_internal","partialspoof_external")

def validate_summary(d):
    if(d["status"]!="PHASE10B_VALIDATION_COMPLETE" or d["version"]!=VERSION
       or d["selection"]["fingerprint"]!=EXPECTED_SELECTION or d["planned_seeds"]!=list(SEEDS)
       or d["hq_internal_test_used"] or d["partialspoof_test_used"] or not d["existing_phase8_results_already_seen"]):
        raise RuntimeError("Phase 10B source protocol is not complete.")
    if set(d["individual_seed_metrics"])!=set(VARIANTS) or set(d["checkpoints"])!=set(VARIANTS):
        raise RuntimeError("Unexpected model variants.")
    seeds={}
    for v in VARIANTS:
        if d["completed_seeds"][v]!=list(SEEDS) or set(d["checkpoints"][v])!={str(x) for x in SEEDS}:
            raise RuntimeError("Incomplete repeats: "+v)
        m={int(s):row for s,row in d["individual_seed_metrics"][v].items()}
        if sorted(m)!=list(SEEDS) or summarize_model(m)!=d["validation_mean_sample_std"][v]:
            raise RuntimeError("Validation summary mismatch: "+v)
        for seed,row in m.items():
            th=row["thresholds"]
            if set(th)!={"utterance_eer","partial_frame_max_f1"} or not all(math.isfinite(x) and 0<=x<=1 for x in th.values()):
                raise RuntimeError("Invalid locked HQ validation threshold.")
            ck=d["checkpoints"][v][str(seed)]
            if row["best_epoch"]!=ck["epoch"] or not 1<=ck["epoch"]<=5:raise RuntimeError("Selected epoch mismatch.")
        seeds[v]=m
    if (paired_differences(seeds["complete_refined"],seeds["xlsr_only_control"])!=d["paired_complete_minus_xlsr"]
        or paired_differences(seeds["complete_refined"],seeds["logmel_baseline"])!=d["paired_complete_minus_logmel"]):
        raise RuntimeError("Paired validation summary mismatch.")
    return seeds

def split_alias(alias):
    variant,seed=alias.rsplit("_seed",1)
    if variant not in VARIANTS or int(seed) not in SEEDS:raise ValueError(alias)
    return variant,int(seed)

def compact_validation(report):
    # Exact comparison with the compact training reports, no torch dependency.
    final=report["selected_validation"]; fixed=final["at_0_5"]; cal=final["at_calibrated_thresholds"]
    return {"best_epoch":report["best_epoch"],"utterance_auc":fixed["utterance"]["roc_auc"],
            "utterance_eer":fixed["utterance"]["eer"],"utterance_accuracy_0_5":fixed["utterance"]["accuracy"],
            "utterance_f1_0_5":fixed["utterance"]["f1"],"all_frame_f1_0_5":fixed["frame_all_annotated"]["f1"],
            "partial_frame_f1_0_5":fixed["frame_partial_only"]["f1"],
            "partial_frame_ap":fixed["partial_frame_average_precision"],
            "calibrated_partial_frame_f1":cal["frame_partial_only"]["f1"],
            "calibrated_utterance_accuracy":cal["utterance"]["accuracy"],
            "calibrated_genuine_frame_fpr":cal["frame_all_annotated"]["false_positive_rate"],
            "thresholds":final["thresholds"]}

def prepare(root):
    root=Path(root)
    p8dir=root/"results/metrics/independent_test"
    if not (p8dir/"locked_test_plan.json").is_file():
        raise RuntimeError("Original Phase 8 plan is missing; do not regenerate it.")
    original,datasets=load_plan(root)
    if original["fingerprint"]!=EXPECTED_PLAN:raise RuntimeError("Original plan changed.")
    old_report=read_json(p8dir/"independent_test_report.json")
    if (old_report["status"]!="BOTH_INDEPENDENT_TESTS_COMPLETE" or old_report["plan_fingerprint"]!=EXPECTED_PLAN
        or old_report["train_or_threshold_tuning_on_tests"] or not old_report["full_test_manifests_evaluated"]):
        raise RuntimeError("Original Phase 8 report changed.")
    if old_report["model_checkpoint_hashes"]!={k:v["sha256"] for k,v in original["models"].items()}:
        raise RuntimeError("Original evaluation checkpoint hashes differ.")
    for name in DATASETS:
        if old_report["datasets"][name]!=read_json(p8dir/(name+"_report.json")):
            raise RuntimeError("Original standalone test report differs: "+name)
        if old_report["datasets"][name]["evaluated_utterances"]!=len(datasets[name]):
            raise RuntimeError("Original report coverage differs.")
    folder=root/"results/metrics/phase10"
    b=read_json(folder/"phase10b_validation_summary.json")
    if b!=read_json(PACKAGE/"phase10b_expected.json"):
        raise RuntimeError("Local Phase 10B report differs from the one uploaded. Preserve files and send error.")
    validate_summary(b)
    if b["encoder"]!=original["encoder"] or b["selection"]["fingerprint"]!=original["selection_fingerprint"]:
        raise RuntimeError("Previous feature encoder/selection differs.")
    for k,sha in b["source_sha256"].items():
        key=k.replace("\\","/")
        p=PACKAGE.parent/"phase10_control"/key if "/" not in key else root/key
        if file_hash(p)!=sha:raise RuntimeError("Prior training code changed: "+k)
    for alias,old in OLD_ALIASES.items():
        v,s=split_alias(alias)
        rec=b["checkpoints"][v][str(s)];spec=original["models"][old]
        if any(rec[k]!=spec[k] for k in ("sha256","path","epoch")) or b["individual_seed_metrics"][v][str(s)]["thresholds"]!=spec["thresholds"]:
            raise RuntimeError("Seed 42 original checkpoint/threshold mismatch.")
    models={}
    for alias in NEW_ORDER:
        v,s=split_alias(alias)
        ck=b["checkpoints"][v][str(s)]
        report_path=(folder/"ssl_only_seed42_report.json" if s==42 else folder/"repeats"/(alias+"_report.json"))
        report=read_json(report_path)
        summary=b["individual_seed_metrics"][v][str(s)]
        if (report["status"]!="VALIDATION_COMPLETE" or report["best_checkpoint_sha256"]!=ck["sha256"]
            or report["best_epoch"]!=ck["epoch"] or compact_validation(report)!=summary
            or report["run"]["seed"]!=s or report["run"]["fingerprint"]!=original["selection_fingerprint"]
            or report.get("hq_internal_test_used") or report.get("partialspoof_test_used")):
            raise RuntimeError("Checkpoint validation report differs: "+alias)
        if file_hash(root/ck["path"])!=ck["sha256"]:raise RuntimeError("Checkpoint bytes changed: "+alias)
        models[alias]={**ck,"variant":v,"seed":s,"run":report["run"],"thresholds":summary["thresholds"]}
    src={p.name:file_hash(p) for p in (PACKAGE/"protocol.py",PACKAGE/"run.py")}
    for key in ("evaluation/run_independent.py","evaluation/independent_plan.py","evaluation/independent_shards.py",
                "evaluation/independent_metrics.py","training/cache_hybrid.py","models/logmel_tcn.py"):
        src[key]=file_hash(root/key)
    plan={"version":TEST_VERSION,"original_plan_fingerprint":EXPECTED_PLAN,"original_report_sha256":file_hash(p8dir/"independent_test_report.json"),
          "phase10b_summary_digest":digest(b),"source_sha256":src,"selection_fingerprint":original["selection_fingerprint"],
          "encoder":original["encoder"],"models":models,"model_order":list(NEW_ORDER),"datasets":original["datasets"],
          "shard_size":original["shard_size"],"reuse_phase8":OLD_ALIASES,"hq_mapping":original["hq_mapping"],
          "external_mapping":original["external_mapping"],"feature_policy":original["feature_policy"],
          "threshold_policy":"Each model's Phase 6/10A/10B HQ validation thresholds and 0.5; no fitting or model selection on the tests.",
          "test_already_seen":True}
    plan["fingerprint"]=digest(plan)[:24]
    path=folder/"phase10c_locked_followup_plan.json"
    if path.exists():
        if read_json(path)!=plan:raise RuntimeError("Follow-up plan changed. Existing output preserved.")
    else:atomic_json(path,plan)
    return plan,datasets,original,old_report

def compact_test(m):
    u=m["utterance"];p=m["frame_partial_only"];f=m["frame_all_annotated"];macro=m["partial_clip_macro"]
    return {"utterance_auc":u["ranking"]["roc_auc"],"utterance_eer":u["ranking"]["eer"],
            "utterance_accuracy_0_5":u["at_0_5"]["accuracy"],"utterance_balanced_accuracy_0_5":u["at_0_5"]["balanced_accuracy"],
            "utterance_accuracy_locked":u["at_locked_hq_threshold"]["accuracy"],
            "utterance_balanced_accuracy_locked":u["at_locked_hq_threshold"]["balanced_accuracy"],
            "utterance_fpr_locked":u["at_locked_hq_threshold"]["false_positive_rate"],
            "utterance_fnr_locked":u["at_locked_hq_threshold"]["false_negative_rate"],
            "all_frame_f1_0_5":f["at_0_5"]["f1"],"all_frame_f1_locked":f["at_locked_hq_threshold"]["f1"],
            "partial_frame_f1_0_5":p["at_0_5"]["f1"],"partial_frame_f1_locked":p["at_locked_hq_threshold"]["f1"],
            "partial_frame_ap":p["ranking"]["average_precision"],"partial_frame_auc":p["ranking"]["roc_auc"],
            "partial_clip_macro_iou_0_5":macro["at_0_5"]["mean_iou"],
            "partial_clip_macro_iou_locked":macro["at_locked_hq_threshold"]["mean_iou"],
            "all_frame_fpr_locked":f["at_locked_hq_threshold"]["false_positive_rate"],
            "thresholds":m["thresholds_locked_from_hq_validation"]}

def stats(rows):
    """Three-seed mean/sample SD and no cherry-picking."""
    if set(rows)!={str(s) for s in SEEDS}:raise ValueError("All seeds required.")
    ans={}
    for k in rows["42"]:
        if k=="thresholds":continue
        vals=[rows[str(s)][k] for s in SEEDS]
        if any(x is None or not math.isfinite(x) for x in vals):raise ValueError("Unexpected missing/nonfinite metric: "+k)
        ans[k]={"mean":statistics.mean(vals),"sample_std":statistics.stdev(vals),"n":3}
    return ans

def paired(a,b):
    return {k:{"mean_difference":statistics.mean(vals),"sample_std":statistics.stdev(vals),"paired_seeds":list(SEEDS)}
            for k in a["42"] if k!="thresholds" for vals in [[a[str(s)][k]-b[str(s)][k] for s in SEEDS]]}

def combine(name,new,old,plan):
    all_models={}
    for v in VARIANTS:
        all_models[v]={}
        for s in SEEDS:
            alias=f"{v}_seed{s}"
            raw=old["models"][OLD_ALIASES[alias]] if alias in OLD_ALIASES else new["models"][alias]
            m=compact_test(raw)
            expected=old["models"][OLD_ALIASES[alias]]["thresholds_locked_from_hq_validation"] if alias in OLD_ALIASES else plan["models"][alias]["thresholds"]
            if m["thresholds"]!=expected:raise RuntimeError("Locked threshold mismatch: "+alias)
            all_models[v][str(s)]=m
    return {"dataset":name,"evaluated_utterances":new["evaluated_utterances"],"known_frames":new["known_frames"],
            "masked_frames":new["masked_frames"],"annotated_partial_utterances":new["annotated_partial_utterances"],
            "individual_seed_metrics":all_models,"test_mean_sample_std":{v:stats(m) for v,m in all_models.items()},
            "paired_complete_minus_xlsr":paired(all_models["complete_refined"],all_models["xlsr_only_control"]),
            "paired_complete_minus_logmel":paired(all_models["complete_refined"],all_models["logmel_baseline"])}
