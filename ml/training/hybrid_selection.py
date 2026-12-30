"""Reproduce pilot membership exactly, independent of model and feature extraction."""
from __future__ import annotations
import json
import hashlib
from collections import Counter
from pathlib import Path

LANGUAGES=("English","German","Spanish")
MODEL_ID="facebook/wav2vec2-xls-r-300m"
CACHE_VERSION="hybrid_pilot_v1"

def load_pilot(root: Path):
    root=Path(root)
    ids_path=root/"results"/"metrics"/"baseline_pilot"/"pilot_ids.json"
    ids=json.loads(ids_path.read_text(encoding="utf-8"))
    man=root/"Datasets"/"manifests_phase2_v2"
    out={}
    for split in ("train","validation"):
        expected=ids[split]
        if not expected or len(expected)!=len(set(expected)): raise ValueError(f"Invalid baseline {split} ID list")
        wanted=set(expected)
        rows={}
        with (man/f"{split}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                r=json.loads(line)
                if r["utterance_id"] not in wanted: continue
                if r["dataset"]!="HQ-MPSD" or r["split"]!=split: raise ValueError("Dataset/split mismatch")
                if r["utterance_id"] in rows: raise ValueError("Duplicate manifest ID")
                rows[r["utterance_id"]]=r
        if set(rows)!=wanted: raise ValueError(f"Missing baseline pilot IDs in {split}: {len(wanted-set(rows))}")
        out[split]=[rows[i] for i in expected]
        if any(r["language"] not in LANGUAGES for r in out[split]): raise ValueError("Unexpected language")
    for field in ("utterance_id","speaker_id","source_id"):
        if {r[field] for r in out["train"]}&{r[field] for r in out["validation"]}: raise ValueError(f"{field} leakage")
    # Keep cache separate if manifests, labels, membership or encoder choice change.
    payload=json.dumps(out,sort_keys=True,ensure_ascii=False,separators=(",",":"))
    fp=hashlib.sha256((CACHE_VERSION+MODEL_ID+payload).encode()).hexdigest()[:20]
    return out,fp

def key_for(row):
    return hashlib.sha256(row["utterance_id"].encode()).hexdigest()[:32]

def group_counts(rows):
    return dict(sorted(Counter(r["language"]+"/"+r["category"] for r in rows).items()))

def receptive_field(kernels,strides):
    if len(kernels)!=len(strides) or not kernels: raise ValueError("Invalid convolution configuration")
    rf=1; jump=1
    for k,s in zip(kernels,strides):
        if k<1 or s<1: raise ValueError("Invalid kernel or stride")
        rf+=(k-1)*jump; jump*=s
    return rf,jump

def aligned_padding(n,rf,hop):
    if min(n,rf,hop)<1 or rf<hop: raise ValueError("Invalid frame alignment")
    t=(n+hop-1)//hop
    left=(rf-hop)//2
    right=rf+(t-1)*hop-n-left
    if right<0: raise AssertionError("Negative padding")
    return left,right,t
