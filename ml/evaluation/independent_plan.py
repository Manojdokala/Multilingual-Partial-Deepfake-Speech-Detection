"""Lock the previously selected models, thresholds and complete independent test manifests."""
from __future__ import annotations
import hashlib,json
from collections import Counter
from pathlib import Path
from training.expanded_selection import load_expanded,read_rows,verify_split,atomic_json

VARIANTS=("no_localization_loss","no_grl","fixed_fusion","uniform_temporal","no_acoustic_descriptors")
MODELS=("baseline","complete_refined")+VARIANTS
VERSION="independent_test_v1"
SHARD_SIZE=128

def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode("utf-8")).hexdigest()

def read_external(root):
    report=json.loads((root/"reports"/"partialspoof_report_v3.json").read_text(encoding="utf-8"))
    if not (report.get("status")=="COMPLETE" and report.get("ps_complete") and report.get("ps_label_archive_checksum_verified")
            and report.get("ps_native_bonafide_value")==1 and report.get("ps_label_count")==71237):
        raise RuntimeError("PartialSpoof v3 verified full manifest is required.")
    path=root/"Datasets"/"manifests_partialspoof_v3"/"external_test.jsonl"
    with path.open(encoding="utf-8") as f: rows=[json.loads(line) for line in f if line.strip()]
    if len(rows)!=71237 or len({r["utterance_id"] for r in rows})!=71237:
        raise RuntimeError("Expected exactly 71,237 uniquely matched PartialSpoof evaluation records.")
    if any(r["dataset"]!="PartialSpoof" or r["split"]!="external_test" or r["language"]!="English"
           or r.get("annotation_source")!="ps_verified_frame20ms" or not r["intervals"]
           or r["utterance_label"] not in (0,1) or not r.get("audio_path") for r in rows):
        raise RuntimeError("Unexpected PartialSpoof manifest row.")
    if Counter(r["utterance_label"] for r in rows)!={0:7355,1:63882}:
        raise RuntimeError("PartialSpoof protocol counts do not match verified audit.")
    # Native mixtures determine partial vs fully manipulated. No model outputs are involved.
    for r in rows:
        labs={v[2] for v in r["intervals"]}
        if not labs<={0,1}: raise RuntimeError("Unexpected PartialSpoof native class.")
        if r["utterance_label"]==0:
            if labs!={0}: raise RuntimeError("Bonafide label mismatch")
            r["category"]="bonafide"
        else:
            # Utterance label is protocol-verified. An extreme clipped tail could
            # theoretically lack an observed fake frame; retain its utterance label
            # and report it as unknown subtype rather than invent a frame.
            r["category"]="partial_fake" if labs=={0,1} else "full_fake" if labs=={1} else "manipulated_subtype_unknown"
    return sorted(rows,key=lambda r:r["utterance_id"]),path

def load_plan(root):
    root=Path(root)
    _,selection,_=load_expanded(root)
    base_report=json.loads((root/"results"/"metrics"/"expanded_hq"/"expanded_hq_report.json").read_text(encoding="utf-8"))
    abl_report=json.loads((root/"results"/"metrics"/"ablation_hq"/"ablation_hq_report.json").read_text(encoding="utf-8"))
    if base_report["status"]!="EXPANDED_VALIDATION_COMPLETE" or abl_report["status"]!="ABLATIONS_VALIDATION_COMPLETE":
        raise RuntimeError("Complete Phase 6 and 7 reports required")
    if any(r["selection"]["fingerprint"]!=selection["fingerprint"] or r.get("external_test_used") or r.get("hq_internal_test_used")
           for r in (base_report,abl_report)):
        raise RuntimeError("Earlier selection changed or independent data already used during training")
    if base_report["encoder"]!=abl_report["encoder"]:
        raise RuntimeError("Encoder metadata disagreement")
    entries={}
    for alias in MODELS:
        if alias=="baseline":
            ref=base_report["models"]["baseline"]; path=root/"checkpoints"/"expanded_hq"/"baseline"/"best.pt"
        elif alias=="complete_refined":
            ref=base_report["models"]["refined"]; path=root/"checkpoints"/"expanded_hq"/"refined"/"best.pt"
        else:
            ref=abl_report["ablation_reports"][alias]; path=root/"checkpoints"/"ablation_hq"/alias/"best.pt"
        th=ref["selected_validation"]["thresholds"]
        if set(th)!={"utterance_eer","partial_frame_max_f1"} or not all(isinstance(v,(float,int)) and 0<=v<=1 for v in th.values()):
            raise ValueError("Invalid locked validation threshold: "+alias)
        entries[alias]={"path":path.relative_to(root).as_posix(),"sha256":file_hash(path),"epoch":ref["best_epoch"],
                        "run":ref["run"],"thresholds":th}
    hq_path=root/"Datasets"/"manifests_phase2_v2"/"internal_test.jsonl"
    hq=sorted(read_rows(root,"internal_test"),key=lambda r:r["utterance_id"])
    for split in ("train","validation"): verify_split(read_rows(root,split),hq)
    for r in hq:
        if r["utterance_label"]!=int(r["category"]!="bonafide"): raise RuntimeError("HQ category/label inconsistency")
    ps,ps_path=read_external(root)
    datasets={}
    for name,rs,path in (("hq_internal",hq,hq_path),("partialspoof_external",ps,ps_path)):
        datasets[name]={"manifest":path.relative_to(root).as_posix(),"manifest_sha256":file_hash(path),
                        "utterances":len(rs),"category_counts":dict(Counter(r["category"] for r in rs)),
                        "language_counts":dict(Counter(r["language"] for r in rs)),
                        "manipulated":sum(r["utterance_label"] for r in rs),
                        "duration_hours":sum(r["duration_s"] for r in rs)/3600}
    plan={"version":VERSION,"selection_fingerprint":selection["fingerprint"],"encoder":base_report["encoder"],
          "model_order":list(MODELS),"models":entries,"datasets":datasets,"shard_size":SHARD_SIZE,
          "all_manifest_rows_included":True,"hq_speaker_source_disjoint":True,
          "threshold_policy":"Use 0.5 and locked HQ expanded validation thresholds. No tuning or model selection on a test set.",
          "hq_mapping":"0 genuine, 1 manipulated, native 2/unknown masked; empirically corroborated, author code not confirmed",
          "external_mapping":"Native PartialSpoof 1 bona fide, 0 manipulated; normalized by verified protocol adapter.",
          "feature_policy":"Exact Phase 6 frozen encoder revision and 20 ms frontend; float16 cache-equivalent features cast to float32 before head. Whole-utterance inference (batch one)."}
    plan["fingerprint"]=digest(plan)[:24]
    path=root/"results"/"metrics"/"independent_test"/"locked_test_plan.json"
    if path.exists():
        old=json.loads(path.read_text(encoding="utf-8"))
        if old!=plan: raise RuntimeError("Locked test plan changed; preserve original results and investigate.")
    else: atomic_json(path,plan)
    return plan,{"hq_internal":hq,"partialspoof_external":ps}
