"""Validated, atomic compact test score shards."""
import zipfile
import numpy as np
from evaluation.independent_plan import MODELS,SHARD_SIZE,digest

def row_digest(rows):
    return digest([r["utterance_id"] for r in rows])

def read_shard(path,rows,plan):
    try:
        with np.load(path,allow_pickle=False) as z:
            if z["plan"].item()!=plan["fingerprint"] or z["ids_hash"].item()!=row_digest(rows):
                return None
            offsets=z["offsets"]; targets=z["targets"]; u=z["utterance"]; f=z["frame"]
        if offsets.shape!=(len(rows)+1,) or offsets.dtype!=np.int64 or offsets[0]!=0 or np.any(np.diff(offsets)<=0):return None
        if targets.dtype!=np.int8 or targets.shape!=(int(offsets[-1]),) or not np.isin(targets,[-1,0,1]).all(): return None
        if u.dtype!=np.float32 or f.dtype!=np.float32 or u.shape!=(len(MODELS),len(rows)) or f.shape!=(len(MODELS),len(targets)): return None
        if not all(np.isfinite(a).all() and ((a>=0)&(a<=1)).all() for a in (u,f)):return None
        return offsets,targets,u,f
    except (OSError,ValueError,KeyError,EOFError,IndexError,zipfile.BadZipFile):
        return None

def write_shard(path,rows,plan,predictor):
    target=[]; us=[]; fs=[]; offsets=[0]
    for r in rows:
        try: y,u,f=predictor.predict(r)
        except Exception as e: raise RuntimeError(f"Test prediction failed for {r['dataset']} {r['utterance_id']}; no sample was skipped. Rerun to resume.") from e
        if len(y)==0: raise RuntimeError("Empty target grid: "+r["utterance_id"])
        target.append(y); us.append(u); fs.append(f); offsets.append(offsets[-1]+len(y))
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,plan=np.array(plan["fingerprint"]),ids_hash=np.array(row_digest(rows)),
                            offsets=np.array(offsets,dtype=np.int64),targets=np.concatenate(target).astype(np.int8),
                            utterance=np.stack(us,axis=1),frame=np.concatenate(fs,axis=1))
    if read_shard(tmp,rows,plan) is None: raise RuntimeError("Shard verification failed: "+str(path))
    tmp.replace(path)

def shards(rows,dest):
    for start in range(0,len(rows),SHARD_SIZE):
        yield start, rows[start:start+SHARD_SIZE],dest/f"shard_{start:06d}.npz"

