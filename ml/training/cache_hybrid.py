"""Cache frozen XLS-R embeddings only for the exact baseline pilot, not the full corpus."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
import soundfile as sf
from transformers import Wav2Vec2Model
from training.hybrid_selection import load_pilot,key_for,MODEL_ID,CACHE_VERSION,receptive_field,aligned_padding
from preprocessing.frame_alignment import frame_targets

class AudioReader:
    def __init__(self,root):
        self.root=Path(root); self.archives={}
        self.mel=torchaudio.transforms.MelSpectrogram(
            sample_rate=16000,n_fft=512,win_length=400,hop_length=320,n_mels=64,
            f_min=20,f_max=7600,center=False,power=2.0)
    def read(self,r):
        if r["archive_path"]:
            p=self.root/r["archive_path"]
            if p not in self.archives: self.archives[p]=zipfile.ZipFile(p)
            with self.archives[p].open(r["member"]) as f:
                y,rate=sf.read(io.BytesIO(f.read()),dtype="float32",always_2d=True)
        else:
            y,rate=sf.read(self.root/r["audio_path"],dtype="float32",always_2d=True)
        x=torch.from_numpy(y.mean(axis=1).copy()).float()
        if not x.numel() or not torch.isfinite(x).all(): raise ValueError(f"Invalid audio: {r['utterance_id']}")
        if rate!=16000: x=torchaudio.functional.resample(x,rate,16000)
        return x
    def features(self,x,r):
        n=x.numel(); left,right,t=aligned_padding(n,512,320)
        power=self.mel(F.pad(x,(left,right)).unsqueeze(0)).squeeze(0).clamp_min(1e-8)
        log=power.log()
        mel=((log-log.mean())/log.std(unbiased=False).clamp_min(1e-5)).transpose(0,1)
        rel_energy=(power.mean(dim=0).log()); rel_energy=(rel_energy-rel_energy.median()).clamp(-10,10)/10
        flatness=(log.mean(dim=0).exp()/power.mean(dim=0)).clamp(0,1)
        flux=F.pad((log[:,1:]-log[:,:-1]).abs().mean(dim=0),(1,0)).clamp(0,10)/10
        descriptors=torch.stack((rel_energy,flatness,flux),dim=-1)
        duration=n/16000
        intervals=[[a,min(b,duration),lab] for a,b,lab in r["intervals"] if a<duration and min(b,duration)>a]
        targets=np.asarray(frame_targets(intervals,duration),dtype=np.int8)
        if mel.shape[0]!=t or descriptors.shape[0]!=t or len(targets)!=t: raise ValueError("Grid size mismatch")
        return mel,descriptors,targets,t

def valid_cache(path,expected_t=None):
    try:
        with np.load(path,allow_pickle=False) as z:
            ns=z["ssl"].shape; nm=z["mel"].shape; na=z["acoustic"].shape; ny=z["targets"].shape
            return len(ns)==2 and ns[1]==1024 and ns[0]>0 and nm==(ns[0],64) and na==(ns[0],3) and ny==(ns[0],) and (expected_t is None or ns[0]==expected_t)
    except (OSError,ValueError,KeyError,zipfile.BadZipFile): return False

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(r"C:\4-2-SEMPROJECT"))
    args=p.parse_args(); root=args.root.resolve()
    if not torch.cuda.is_available(): raise SystemExit("CUDA unavailable; use your existing working Phase 3 GPU environment.")
    pilot,fingerprint=load_pilot(root); rows=pilot["train"]+pilot["validation"]
    dest=root/"features"/CACHE_VERSION/fingerprint; dest.mkdir(parents=True,exist_ok=True)
    model_meta=dest/"encoder.json"
    complete=dest/"complete.json"
    if complete.is_file():
        info=json.loads(complete.read_text(encoding="utf-8"))
        if info.get("fingerprint")==fingerprint and info.get("count")==len(rows) and all(valid_cache(dest/(key_for(r)+".npz")) for r in rows):
            print("Complete compatible pilot cache already exists.",dest,flush=True); return
    if shutil.disk_usage(dest).free < 4*1024**3:
        raise SystemExit("Need at least 4 GiB free space for pilot cache/model files. Delete unrelated files manually or free disk space.")
    print("Loading frozen pretrained XLS-R-300M. First run downloads model weights.",flush=True)
    # Hold encoder in FP16, no gradients, batch size one. Separate process from head training.
    enc=Wav2Vec2Model.from_pretrained(MODEL_ID,torch_dtype=torch.float16).eval()
    revision=str(getattr(enc.config,"_commit_hash",None) or "unreported")
    if model_meta.exists():
        old=json.loads(model_meta.read_text(encoding="utf-8"))
        if old.get("revision")!=revision:
            raise SystemExit("Encoder revision changed. Rename existing cache directory before rerun to avoid mixing features.")
    rf,hop=receptive_field(enc.config.conv_kernel,enc.config.conv_stride)
    if hop!=320 or rf!=400 or enc.config.hidden_size!=1024:
        raise RuntimeError(f"Unexpected XLS-R geometry: rf={rf}, hop={hop}, dim={enc.config.hidden_size}")
    meta={"model_id":MODEL_ID,"revision":revision,"hidden_size":1024,"sample_rate":16000,
          "hop_samples":hop,"receptive_field_samples":rf,"fingerprint":fingerprint}
    model_meta.write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    enc.requires_grad_(False); enc=enc.to("cuda")
    reader=AudioReader(root); done=0
    for i,r in enumerate(rows,1):
        output=dest/(key_for(r)+".npz")
        if valid_cache(output):
            done+=1
        else:
            try:
                x=reader.read(r); mel,acoustic,targets,t=reader.features(x,r)
                # Normalize unpadded audio first as in the Wav2Vec2 frontend.
                x=(x-x.mean())/x.std(unbiased=False).clamp_min(1e-5)
                left,right,want=aligned_padding(x.numel(),rf,hop)
                waveform=F.pad(x,(left,right)).unsqueeze(0).to("cuda",dtype=torch.float16)
                with torch.inference_mode():
                    ssl=enc(input_values=waveform,return_dict=True).last_hidden_state.squeeze(0).float().cpu().numpy()
                if ssl.shape!=(t,1024) or want!=t or not np.isfinite(ssl).all():
                    raise ValueError(f"Invalid encoder output shape {ssl.shape}, expected {(t,1024)}")
                temp=output.with_suffix(".tmp")
                with temp.open("wb") as f:
                    np.savez(f,ssl=ssl.astype(np.float16),mel=mel.numpy().astype(np.float16),
                             acoustic=acoustic.numpy().astype(np.float16),targets=targets)
                temp.replace(output); done+=1
            except torch.cuda.OutOfMemoryError as e:
                raise RuntimeError("XLS-R ran out of GPU memory. Close other GPU apps; cache resumes on rerun.") from e
            except Exception as e:
                raise RuntimeError(f"Feature extraction failed for {r['utterance_id']}: {e}") from e
        if i%25==0 or i==len(rows):
            print(f"Cached {done}/{len(rows)} clips | GPU peak {torch.cuda.max_memory_allocated()/1024**2:.0f} MiB",flush=True)
    complete.write_text(json.dumps({**meta,"count":done},indent=2)+"\n",encoding="utf-8")
    print("Pilot cache complete:",dest,flush=True)
if __name__=="__main__": main()
