"""Cache pinned XLS-R features with incremental recovery, no network downloads."""
from __future__ import annotations
import argparse,json,math,os,shutil,zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from training.cache_hybrid import AudioReader
from training.hybrid_selection import MODEL_ID,CACHE_VERSION,key_for,receptive_field,aligned_padding
from training.expanded_selection import load_expanded, cache_path, atomic_json, REVISION
from transformers import Wav2Vec2Model

def valid(path, expected_t=None):
    try:
        with np.load(path,allow_pickle=False) as z:
            t=z["targets"].shape[0]
            return (t>0 and (expected_t is None or t==expected_t) and
                z["ssl"].shape==(t,1024) and z["mel"].shape==(t,64) and z["acoustic"].shape==(t,3)
                and z["targets"].shape==(t,) and np.isin(z["targets"],[-1,0,1]).all()
                and all(np.isfinite(z[k]).all() for k in ("ssl","mel","acoustic")))
    except (OSError,ValueError,KeyError,IndexError,EOFError,zipfile.BadZipFile):
        return False

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    a=p.parse_args(); root=a.root.resolve()
    if not torch.cuda.is_available(): raise SystemExit("CUDA unavailable")
    rows,plan,pilot_fp=load_expanded(root,write=True)
    rows=rows["train"]+rows["validation"]
    dest=cache_path(root,plan["fingerprint"]); dest.mkdir(parents=True,exist_ok=True)
    old=root/"features"/CACHE_VERSION/pilot_fp
    pilot_meta=json.loads((old/"complete.json").read_text(encoding="utf-8"))
    if pilot_meta.get("revision")!=REVISION or pilot_meta.get("fingerprint")!=pilot_fp:
        raise RuntimeError("Prior cache does not match pinned encoder or pilot selection")
    meta={"model_id":MODEL_ID,"revision":REVISION,"hidden_size":1024,"sample_rate":16000,
          "hop_samples":320,"receptive_field_samples":400,"fingerprint":plan["fingerprint"]}
    meta_path=dest/"encoder.json"
    if meta_path.exists():
        try: current=json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError: raise RuntimeError("Expanded encoder metadata unreadable; investigate before reuse")
        if current!=meta: raise RuntimeError("Expanded encoder metadata changed")
    else: atomic_json(meta_path,meta)
    print("Expanded experiment:",json.dumps(plan,indent=2),flush=True)
    missing=[]; reused=0
    for i,r in enumerate(rows,1):
        target=dest/(key_for(r)+".npz")
        if valid(target): continue
        source=old/target.name
        if valid(source):
            tmp=target.with_suffix(".tmp")
            if tmp.exists(): tmp.unlink()
            try: os.link(source,tmp)
            except OSError: shutil.copy2(source,tmp)
            tmp.replace(target)
            reused+=1
        else: missing.append(r)
        if i%500==0: print(f"Cache scan {i}/{len(rows)}",flush=True)
    estimated=sum(math.ceil(r["duration_s"]*50)*2183+4096 for r in missing)
    if shutil.disk_usage(dest).free<estimated*1.15+2*1024**3:
        raise SystemExit(f"Insufficient free space: need about {estimated*1.15/1024**3+2:.1f} GiB for remaining features and safety margin.")
    print(f"Existing/reused {len(rows)-len(missing)}/{len(rows)}; new {len(missing)}; newly linked or copied {reused}.",flush=True)
    if missing:
        # Read the exact verified local weights, avoiding redownloads.
        enc=Wav2Vec2Model.from_pretrained(MODEL_ID,revision=REVISION,local_files_only=True,
                                        torch_dtype=torch.float16).eval()
        rf,hop=receptive_field(enc.config.conv_kernel,enc.config.conv_stride)
        if (rf,hop,enc.config.hidden_size)!=(400,320,1024):
            raise RuntimeError("Unexpected XLS-R feature geometry")
        enc.requires_grad_(False); enc=enc.to("cuda")
        reader=AudioReader(root)
        for i,r in enumerate(missing,1):
            output=dest/(key_for(r)+".npz")
            try:
                x=reader.read(r); mel,acoustic,targets,t=reader.features(x,r)
                x=(x-x.mean())/x.std(unbiased=False).clamp_min(1e-5)
                left,right,want=aligned_padding(x.numel(),rf,hop)
                with torch.inference_mode():
                    waveform=F.pad(x,(left,right)).unsqueeze(0).to("cuda",dtype=torch.float16)
                    ssl=enc(input_values=waveform,return_dict=True).last_hidden_state.squeeze(0).float().cpu().numpy()
                if ssl.shape!=(t,1024) or want!=t or not np.isfinite(ssl).all():
                    raise ValueError("Invalid encoder output")
                tmp=output.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez(f,ssl=ssl.astype(np.float16),mel=mel.numpy().astype(np.float16),
                             acoustic=acoustic.numpy().astype(np.float16),targets=targets)
                if not valid(tmp, t): raise ValueError("Invalid newly generated feature file")
                tmp.replace(output)
            except Exception as e:
                raise RuntimeError(f"Failed for {r['utterance_id']}; rerun launcher to resume") from e
            if i%25==0 or i==len(missing):
                print(f"New clips {i}/{len(missing)} | overall {len(rows)-len(missing)+i}/{len(rows)} | peak CUDA {torch.cuda.max_memory_allocated()/1024**2:.0f} MiB",flush=True)
    atomic_json(dest/"complete.json",{**meta,"count":len(rows)})
    print("Expanded feature cache complete:",dest,flush=True)
if __name__=="__main__": main()
