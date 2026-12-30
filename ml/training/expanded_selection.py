"""Freeze an expanded HQ-only experiment, with a validation subset not used by pilots."""
from __future__ import annotations
from pathlib import Path
from collections import defaultdict, Counter
import json, hashlib, random, math
from training.hybrid_selection import load_pilot, group_counts, CACHE_VERSION, MODEL_ID, key_for

REVISION="1a640f32ac3e39899438a2931f9924c02f080a54"
VERSION="expanded_hq_v1"
LANGUAGES=("English","German","Spanish")
CATEGORIES=("bonafide","full_fake","partial_fake")
TRAIN_CAP=600
VAL_CAP=150
SEED=42

def atomic_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)

def read_rows(root,split):
    with (root/"Datasets"/"manifests_phase2_v2"/(split+".jsonl")).open(encoding="utf-8") as f:
        rows=[json.loads(line) for line in f if line.strip()]
    if not rows or len({r["utterance_id"] for r in rows})!=len(rows):
        raise ValueError("Empty or duplicate HQ manifest: "+split)
    if any(r["dataset"]!="HQ-MPSD" or r["split"]!=split or
           r["language"] not in LANGUAGES or r["category"] not in CATEGORIES or
           not r.get("source_id") or not r.get("speaker_id") for r in rows):
        raise ValueError("Unexpected HQ manifest contents: "+split)
    return rows

def choose_rows(rows, include_ids, exclude_ids, cap, seed):
    if include_ids & exclude_ids: raise ValueError("Overlapping include and exclude IDs")
    groups=defaultdict(list)
    for r in rows: groups[(r["language"],r["category"])].append(r)
    selected=[]
    for lang in LANGUAGES:
        for cat in CATEGORIES:
            rs=sorted(groups[(lang,cat)],key=lambda r:r["utterance_id"])
            keep=[r for r in rs if r["utterance_id"] in include_ids]
            available=[r for r in rs if r["utterance_id"] not in include_ids|exclude_ids]
            if len(keep)>cap or len(keep)+len(available)<cap:
                raise ValueError(f"Cannot sample {cap} from {lang}/{cat}; kept={len(keep)}, available={len(available)}")
            random.Random(f"{seed}/{lang}/{cat}").shuffle(available)
            selected+=keep+available[:cap-len(keep)]
    random.Random(seed).shuffle(selected)
    ids={r["utterance_id"] for r in selected}
    if not include_ids<=ids or ids&exclude_ids or len(ids)!=len(selected):
        raise ValueError("Selection invariant failed")
    return selected

def verify_split(tr,va):
    for k in ("utterance_id","speaker_id","source_id"):
        if {r[k] for r in tr}&{r[k] for r in va}: raise ValueError(f"HQ {k} leakage")

def load_expanded(root, write=False):
    root=Path(root)
    pilot,pilot_fp=load_pilot(root)
    all_train=read_rows(root,"train"); all_val=read_rows(root,"validation")
    verify_split(all_train,all_val)
    tr=choose_rows(all_train,{r["utterance_id"] for r in pilot["train"]},set(),TRAIN_CAP,SEED)
    va=choose_rows(all_val,set(),{r["utterance_id"] for r in pilot["validation"]},VAL_CAP,SEED+99)
    verify_split(tr,va)
    payload=json.dumps({"train":tr,"validation":va},sort_keys=True,separators=(",",":"),ensure_ascii=False)
    fp=hashlib.sha256((VERSION+MODEL_ID+REVISION+payload).encode()).hexdigest()[:20]
    plan={"fingerprint":fp,"version":VERSION,"model_id":MODEL_ID,"revision":REVISION,
          "seed":SEED,"train_size":len(tr),"validation_size":len(va),
          "train_groups":group_counts(tr),"validation_groups":group_counts(va),
          "pilot_train_retained":len(pilot["train"]),"pilot_validation_overlap":0,
          "speaker_source_disjoint":True,"external_test_used":False,
          "hq_numeric_mapping_provisional":True,
          "train_annotated_partial":sum(r["category"]=="partial_fake" and bool(r["intervals"]) for r in tr),
          "validation_annotated_partial":sum(r["category"]=="partial_fake" and bool(r["intervals"]) for r in va),
          "cache_estimated_gib":round(sum(math.ceil(r["duration_s"]*50)*2183+2048 for r in tr+va)/1024**3,2)}
    path=root/"results"/"metrics"/"expanded_hq"/"selection.json"
    record={**plan,"train_ids":[r["utterance_id"] for r in tr],"validation_ids":[r["utterance_id"] for r in va]}
    if path.exists():
        old=json.loads(path.read_text(encoding="utf-8"))
        if old!=record: raise RuntimeError("Expanded selection changed. Preserve the existing experiment; investigate before rerun.")
    elif write: atomic_json(path,record)
    else: raise FileNotFoundError("Run expanded cache stage to freeze selection first")
    return {"train":tr,"validation":va},plan,pilot_fp

def cache_path(root,fp):
    return Path(root)/"features"/VERSION/fp
