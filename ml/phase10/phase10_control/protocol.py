"""Read-only checks for the frozen Phase 6 source experiment."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np
from training.expanded_selection import load_expanded,cache_path
from training.hybrid_selection import key_for
from preprocessing.frame_alignment import frame_targets

VERSION="ssl_only_control_v1"
REQUIRED_OBJECTIVE={"original_task":1.0,"language":0.1,"partial_balanced_bce":0.75,"partial_dice":0.4}
EXPECTED={"epochs":5,"seed":42,"batch_size":2,"accumulate":4,"lr":0.0003,"weight_decay":0.0001}
EXPECTED_PLAN="64ea273576d72226d53fdcda"
EXPECTED_SELECTION="0c9612ac12409d723d98"
DESCRIPTION="Frozen XLS-R embeddings only, retaining the identical adaptive temporal blocks, utterance/frame/language heads, and multitask loss. No log-Mel or acoustic descriptors enter the network."

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def source_info(root,require_cache=True):
    root=Path(root)
    sets,selection,_=load_expanded(root)
    if selection["fingerprint"]!=EXPECTED_SELECTION:
        raise RuntimeError("This package expects the uploaded, verified Phase 6 selection.")
    phase6=read_json(root/"results/metrics/expanded_hq/expanded_hq_report.json")
    if (phase6["status"]!="EXPANDED_VALIDATION_COMPLETE" or phase6["selection"]!=selection
        or phase6.get("external_test_used") or phase6.get("hq_internal_test_used")):
        raise RuntimeError("Phase 6 source experiment changed.")
    full=phase6["models"]["refined"]; base=phase6["models"]["baseline"]
    cfg=full["run"]
    for key,value in EXPECTED.items():
        if cfg.get(key)!=value or base["run"].get(key)!=value:
            raise RuntimeError("Original optimizer/training protocol differs: "+key)
    if cfg["loss_weights"]!=REQUIRED_OBJECTIVE or cfg["fingerprint"]!=selection["fingerprint"]:
        raise RuntimeError("Original objective/selection differs.")
    if cfg["criterion"]!=base["run"]["criterion"]:
        raise RuntimeError("Original selection policy differs.")
    cache=cache_path(root,selection["fingerprint"])
    enc=phase6["encoder"]
    if (enc["fingerprint"]!=selection["fingerprint"] or enc["revision"]!=selection["revision"]
        or enc["count"]!=selection["train_size"]+selection["validation_size"]):
        raise RuntimeError("Phase 6 encoder metadata differs.")
    if require_cache:
        if read_json(cache/"complete.json")!=enc:
            raise RuntimeError("Existing Phase 6 feature cache metadata does not match. Do not recache automatically.")
    locked=read_json(root/"results/metrics/independent_test/locked_test_plan.json")
    if locked["fingerprint"]!=EXPECTED_PLAN or locked["selection_fingerprint"]!=selection["fingerprint"]:
        raise RuntimeError("Original locked test plan differs.")
    # Check previous model bytes, but do not read test rows, targets, scores or summaries.
    original={}
    for alias,ref in (("baseline",base),("complete_refined",full)):
        m=locked["models"][alias]
        path=root/m["path"]
        sha=file_hash(path)
        if sha!=m["sha256"] or m["run"]!=ref["run"] or m["epoch"]!=ref["best_epoch"]:
            raise RuntimeError("Original checkpoint changed: "+alias)
        original[alias]={"sha256":sha,"path":m["path"],"epoch":m["epoch"]}
    return sets,selection,cache,enc,phase6,original

def expected_targets(row):
    n=round(row["duration_s"]*row["sample_rate"])
    n16=(n*16000+row["sample_rate"]-1)//row["sample_rate"]
    duration=n16/16000
    intervals=[[a,min(b,duration),lab] for a,b,lab in row["intervals"] if a<duration and min(b,duration)>a]
    return np.asarray(frame_targets(intervals,duration),dtype=np.int8)

def verify_cache_targets(sets,cache):
    """Verify each cached source target against the verified HQ manifest, without re-extracting audio."""
    stats={}
    for split,rows in sets.items():
        num_frames=0; known_frames=0
        for i,r in enumerate(rows,1):
            p=Path(cache)/(key_for(r)+".npz")
            if not p.is_file():
                raise FileNotFoundError(f"Missing Phase 6 feature cache: {p}. Stop; do not download or rebuild automatically.")
            with np.load(p,allow_pickle=False) as z:
                actual=z["targets"]
                target=expected_targets(r)
                if actual.dtype!=np.int8 or not np.array_equal(actual,target):
                    raise RuntimeError("Cached targets differ from verified manifest: "+r["utterance_id"])
            num_frames+=len(actual); known_frames+=int((actual>=0).sum())
            if i%500==0 or i==len(rows):
                print(f"Verified cached {split} targets: {i}/{len(rows)}",flush=True)
        stats[split]={"utterances":len(rows),"frames":num_frames,"known_frames":known_frames}
    return stats
