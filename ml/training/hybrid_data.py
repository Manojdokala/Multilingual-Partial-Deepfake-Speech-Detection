import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from training.hybrid_selection import LANGUAGES,key_for

class CachedPilot(Dataset):
    def __init__(self,rows,cache):
        self.rows=rows; self.cache=Path(cache)
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with np.load(self.cache/(key_for(r)+".npz"),allow_pickle=False) as z:
            ssl=torch.from_numpy(z["ssl"].astype("float32"))
            mel=torch.from_numpy(z["mel"].astype("float32"))
            acoustic=torch.from_numpy(z["acoustic"].astype("float32"))
            targets=torch.from_numpy(z["targets"].astype("float32"))
        t=targets.numel()
        if ssl.shape!=(t,1024) or mel.shape!=(t,64) or acoustic.shape!=(t,3):
            raise ValueError(f"Invalid cache for {r['utterance_id']}")
        return {"ssl":ssl,"mel":mel,"acoustic":acoustic,"targets":targets,
                "utterance":float(r["utterance_label"]),"language_id":LANGUAGES.index(r["language"]),
                "language":r["language"],"category":r["category"],"id":r["utterance_id"]}

def collate(items):
    b=len(items); t=max(x["targets"].numel() for x in items)
    out={"ssl":torch.zeros(b,t,1024),"mel":torch.zeros(b,t,64),
         "acoustic":torch.zeros(b,t,3),"targets":torch.full((b,t),-1.),
         "valid":torch.zeros(b,t,dtype=torch.bool)}
    for i,x in enumerate(items):
        n=x["targets"].numel()
        for k in ("ssl","mel","acoustic","targets"): out[k][i,:n]=x[k]
        out["valid"][i,:n]=True
    out["utterance"]=torch.tensor([x["utterance"] for x in items],dtype=torch.float32)
    out["language_id"]=torch.tensor([x["language_id"] for x in items],dtype=torch.long)
    for k in ("language","category","id"): out[k]=[x[k] for x in items]
    return out
