"""Load HQ-MPSD directly from existing ZIP archives, no extraction/large cache."""
from __future__ import annotations
import io
import json
import math
import random
import zipfile
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import torchaudio
import soundfile as sf
from preprocessing.frame_alignment import frame_targets

def read_manifest(path,expected_split):
    with Path(path).open(encoding="utf-8") as f:
        rows=[json.loads(line) for line in f if line.strip()]
    if not rows: raise ValueError(f"Empty manifest: {path}")
    if any(r["dataset"]!="HQ-MPSD" or r["split"]!=expected_split for r in rows):
        raise ValueError("Training/validation datasets must contain HQ-MPSD only and match the split")
    if len(set(r["utterance_id"] for r in rows))!=len(rows):
        raise ValueError("Duplicate manifest utterance IDs")
    return rows

def pilot_subset(rows, max_per_group, seed):
    groups=defaultdict(list)
    for r in rows: groups[(r["language"],r["category"])].append(r)
    out=[]
    for k,rs in sorted(groups.items()):
        random.Random(seed).shuffle(rs)
        out.extend(rs[:max_per_group])
    random.Random(seed+1).shuffle(out)
    return out

def group_counts(rows):
    counts=Counter((r["language"],r["category"]) for r in rows)
    return {f"{k[0]}/{k[1]}":v for k,v in sorted(counts.items())}

class HQDataset(Dataset):
    def __init__(self,root,rows):
        self.root=Path(root); self.rows=rows; self.archives={}
        self.mel=torchaudio.transforms.MelSpectrogram(
            sample_rate=16000,n_fft=512,win_length=400,hop_length=320,n_mels=64,
            f_min=20,f_max=7600,center=False,power=2.0)
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        try:
            if r["archive_path"]:
                path=self.root/r["archive_path"]
                if path not in self.archives: self.archives[path]=zipfile.ZipFile(path)
                with self.archives[path].open(r["member"]) as f:
                    audio,rate=sf.read(io.BytesIO(f.read()),dtype="float32",always_2d=True)
            else:
                audio,rate=sf.read(self.root/r["audio_path"],dtype="float32",always_2d=True)
            x=torch.from_numpy(audio.mean(axis=1).copy()).float()
            if not len(x) or not torch.isfinite(x).all(): raise ValueError("invalid waveform")
            if rate!=16000: x=torchaudio.functional.resample(x,rate,16000)
            # STFT windows centered on 20 ms grid midpoints (10,30,50,... ms).
            # Pad enough to represent the final partial frame without changing labels.
            n=x.numel(); t=max(1,math.ceil(n/320))
            left=96; right=512+320*(t-1)-n-left
            x=F.pad(x,(left,max(0,right)))
            mel=self.mel(x.unsqueeze(0)).squeeze(0).clamp_min(1e-8).log()
            if mel.shape[-1]!=t: raise ValueError(f"feature frame mismatch {mel.shape[-1]} != {t}")
            # Per-utterance standardization; no statistics fitted on external data.
            mel=(mel-mel.mean())/(mel.std(unbiased=False).clamp_min(1e-5))
            duration=n/16000.0
            # The native annotation bounds were checked during phase 2. Permit a
            # tiny sample-rounding difference after resampling, but never invent a tail.
            intervals=[[a,min(b,duration),lab] for a,b,lab in r["intervals"] if a<duration and min(b,duration)>a]
            y=frame_targets(intervals,duration)
            if len(y)!=t: raise ValueError("frame target length mismatch")
            return {"mel":mel,"targets":torch.tensor(y,dtype=torch.float32),
                    "utterance":float(r["utterance_label"]),"id":r["utterance_id"],
                    "language":r["language"],"category":r["category"]}
        except Exception as e:
            raise RuntimeError(f"Audio read failed for {r['utterance_id']}: {e}") from e

def collate(items):
    t=max(x["mel"].shape[-1] for x in items); b=len(items)
    m=torch.zeros(b,64,t); y=torch.full((b,t),-1.); valid=torch.zeros(b,t,dtype=torch.bool)
    for i,x in enumerate(items):
        n=x["mel"].shape[-1]
        m[i,:,:n]=x["mel"]; y[i,:n]=x["targets"]; valid[i,:n]=True
    return {"mel":m,"targets":y,"valid":valid,
            "utterance":torch.tensor([x["utterance"] for x in items]),
            "id":[x["id"] for x in items],"language":[x["language"] for x in items],
            "category":[x["category"] for x in items]}
