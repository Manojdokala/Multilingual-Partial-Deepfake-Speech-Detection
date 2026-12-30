"""Offset-tolerant, read-only corroboration of HQ 0/1 label semantics using train pairs.
This is empirical support, not a replacement for author documentation.
"""
from __future__ import annotations
import argparse,io,random,zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from training.expanded_selection import read_rows,atomic_json

def reference_stats(y,m):
    y=np.asarray(y,dtype=np.float64)
    if len(y)<m: raise ValueError("Reference shorter than query")
    n=len(y)+m-1; fft_size=1<<(n-1).bit_length()
    c=np.r_[0.,np.cumsum(y)]; c2=np.r_[0.,np.cumsum(y*y)]
    sums=c[m:]-c[:-m]; energies=c2[m:]-c2[:-m]-sums*sums/m
    denom=np.sqrt(np.maximum(energies,0.))
    # Exclude near-silent windows (correlation is unreliable there).
    threshold=max(1e-4,np.std(y)*.05)*np.sqrt(m)
    return np.fft.rfft(y,n=fft_size),denom,denom>=threshold,fft_size,len(y)

def max_match(q,stats):
    q=np.asarray(q,dtype=np.float64)
    q=q-q.mean()
    m=len(q); qnorm=np.linalg.norm(q)
    if qnorm<1e-4*np.sqrt(m): return None
    fft,denom,usable,nfft,n=stats
    if not usable.any(): return None
    dots=np.fft.irfft(fft*np.fft.rfft(q[::-1],n=nfft),n=nfft)[m-1:n]
    scores=dots[usable]/(denom[usable]*qnorm)
    return float(np.clip(scores.max(),-1.,1.))

def offsets(intervals,lab,rate,n,m,seed,cap=5):
    choices=[]
    margin=round(.03*rate)
    for a,b,l in intervals:
        if l!=lab: continue
        start=max(0,round(a*rate)+margin); end=min(n,round(b*rate)-margin)
        if end-start>=m:
            choices.extend(range(start,end-m+1,max(1,m)))
    random.Random(seed).shuffle(choices)
    return choices[:cap]

def main():
    import soundfile as sf
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    a=p.parse_args(); root=a.root.resolve()
    rows=read_rows(root,"train")
    bona=defaultdict(list); archives={}
    for r in rows:
        if r["category"]=="bonafide": bona[r["source_id"]].append(r)
    def read(r):
        if r["archive_path"]:
            f=root/r["archive_path"]
            if f not in archives: archives[f]=zipfile.ZipFile(f)
            with archives[f].open(r["member"]) as z:
                y,rate=sf.read(io.BytesIO(z.read()),dtype="float32",always_2d=True)
        else: y,rate=sf.read(root/r["audio_path"],dtype="float32",always_2d=True)
        return y.mean(axis=1),rate
    result={}
    for lang in ("German","Spanish"):
        candidates=[r for r in rows if r["language"]==lang and r["category"]=="partial_fake"
                    and "partial_fake_clean" in (r.get("member") or "").lower()
                    and r["intervals"] and r["source_id"] in bona]
        random.Random(42).shuffle(candidates)
        selected=[]; all_scores={0:[],1:[]}
        for r in candidates[:100]:
            ref=min(bona[r["source_id"]],key=lambda b:abs(b["duration_s"]-r["duration_s"]))
            x,sr=read(r); y,yr=read(ref)
            if sr!=yr: continue
            m=round(.06*sr)
            if min(len(x),len(y))<m: continue
            windows={lab:offsets(r["intervals"],lab,sr,len(x),m,42+lab) for lab in (0,1)}
            if not all(windows.values()): continue
            stats=reference_stats(y,m)
            scores={lab:[v for off in windows[lab] if (v:=max_match(x[off:off+m],stats)) is not None] for lab in (0,1)}
            if not all(scores.values()): continue
            for lab in (0,1): all_scores[lab].extend(scores[lab])
            selected.append({"partial_id":r["utterance_id"],"bonafide_id":ref["utterance_id"],
                             "label0_correlations":scores[0],"label1_correlations":scores[1]})
            if len(selected)%10==0: print(f"Label audit {lang}: {len(selected)} pairs",flush=True)
            if len(selected)>=40: break
        result[lang]={"pairs":len(selected),"candidate_count":len(candidates),
                      "label_statistics":{str(lab):{"n_windows":len(all_scores[lab]),
                         "median_best_correlation":float(np.median(all_scores[lab])) if all_scores[lab] else None,
                         "high_matches_ge_0_98":sum(v>=.98 for v in all_scores[lab]),
                         "high_match_fraction":sum(v>=.98 for v in all_scores[lab])/len(all_scores[lab]) if all_scores[lab] else None}
                         for lab in (0,1)},"details":selected}
    for z in archives.values(): z.close()
    out={"status":"EMPIRICAL_CORROBORATION_ONLY","training_manifest_only":True,
         "method":"60 ms waveform windows inside manifest-labeled spans, searched across matching bonafide recording by normalized zero-mean correlation; no same-duration restriction. 30 ms margin from boundaries; high correlation threshold 0.98.",
         "interpretation":"If manifest label 0 windows match genuine waveforms much more often than label 1, this supports 0=bonafide and 1=fake. Codec/noise/time changes can reduce correlation; high matches can occur coincidentally. Native transition code remains masked. This is not author confirmation, and no label automatically changes.",
         "languages":result}
    path=root/"results"/"metrics"/"ablation_hq"/"native_alignment_audit.json"
    atomic_json(path,out); print("Offset-tolerant label audit:",path,flush=True)
if __name__=="__main__": main()
