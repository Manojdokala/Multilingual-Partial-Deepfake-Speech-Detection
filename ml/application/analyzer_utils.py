"""Pure helpers for 20-ms score localization and local waveform playback."""
from __future__ import annotations
import base64,io,math,wave
import numpy as np

HOP_SECONDS=.02
MAX_SECONDS=30
MAX_BYTES=25*1024**2
SAMPLE_RATE=16000

def score_regions(scores,threshold,duration,hop=HOP_SECONDS):
    s=np.asarray(scores,dtype=np.float32)
    if s.ndim!=1 or not len(s) or not np.isfinite(s).all() or ((s<0)|(s>1)).any():
        raise ValueError("Invalid frame scores")
    if not 0<=threshold<=1 or duration<=0 or len(s)!=math.ceil(duration/hop-1e-9):
        raise ValueError("Invalid score timeline")
    flagged=s>=np.float32(threshold)
    runs=np.diff(np.r_[False,flagged,False].astype(np.int8))
    starts=np.flatnonzero(runs==1); ends=np.flatnonzero(runs==-1)
    return [{"start_s":float(a*hop),"end_s":float(min(b*hop,duration)),
             "duration_s":float(min(b*hop,duration)-a*hop),
             "mean_score":float(s[a:b].mean()),"peak_score":float(s[a:b].max()),
             "frames":int(b-a)} for a,b in zip(starts,ends)]

def waveform_envelope(samples,max_bins=560):
    x=np.asarray(samples,dtype=np.float32).reshape(-1)
    if not len(x) or not np.isfinite(x).all(): raise ValueError("Invalid waveform")
    bins=min(max_bins,len(x)); edges=np.linspace(0,len(x),bins+1,dtype=np.int64)
    peak=max(float(np.max(np.abs(x))),1e-9)
    return [[float(x[a:b].min()/peak),float(x[a:b].max()/peak)] for a,b in zip(edges,edges[1:])]

def wav_base64(samples,rate=SAMPLE_RATE):
    pcm=np.rint(np.clip(np.asarray(samples),-1,1)*32767).astype("<i2")
    b=io.BytesIO()
    with wave.open(b,"wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm.tobytes())
    return base64.b64encode(b.getvalue()).decode("ascii")

def reference_regions(intervals,duration):
    return [{"start_s":max(0.,float(a)),"end_s":min(float(b),duration)}
            for a,b,lab in intervals if lab==1 and min(float(b),duration)>max(0.,float(a))]

def build_result(scores,utterance,thresholds,x,name,reference=None):
    duration=len(x)/SAMPLE_RATE
    regions=score_regions(scores,thresholds["partial_frame_max_f1"],duration)
    flagged=sum(r["duration_s"] for r in regions)
    return {"filename":name,"duration_s":duration,"sample_rate":SAMPLE_RATE,
            "frame_hop_ms":20,"utterance_score":float(utterance),
            "utterance_threshold":thresholds["utterance_eer"],
            "frame_threshold":thresholds["partial_frame_max_f1"],
            "utterance_flagged":bool(utterance>=thresholds["utterance_eer"]),
            "flagged_regions":regions,"flagged_duration_s":flagged,
            "flagged_fraction":flagged/duration,"frame_scores":np.asarray(scores,dtype=np.float32).tolist(),
            "waveform":waveform_envelope(x),"audio_wav_base64":wav_base64(x),
            "dataset_reference":reference}
