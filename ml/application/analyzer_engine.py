"""Local inference with exactly the Phase 8 frozen complete model. No training or tuning."""
from __future__ import annotations
import hashlib,io,json,random,threading,time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from transformers import Wav2Vec2Model
from models.adaptive_hybrid import AdaptiveHybrid
from training.cache_hybrid import AudioReader
from training.hybrid_selection import aligned_padding,receptive_field
from application.analyzer_utils import MAX_BYTES,MAX_SECONDS,SAMPLE_RATE,build_result,reference_regions

ALIAS="complete_refined"

def sha256_file(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def get_example_rows(root):
    """Reservoir-sample candidates deterministically, based only on reference annotation."""
    specs={"hq_genuine":("HQ-MPSD","Genuine recording",0,False),
           "hq_partial":("HQ-MPSD","Partially manipulated recording",1,True),
           "ps_partial":("PartialSpoof","Partially manipulated recording",1,True)}
    chosen={}; counts={k:0 for k in specs}; rng={k:random.Random(42) for k in specs}
    for dataset,rel in (("HQ-MPSD","Datasets/manifests_phase2_v2/internal_test.jsonl"),
                        ("PartialSpoof","Datasets/manifests_partialspoof_v3/external_test.jsonl")):
        path=root/rel
        if not path.is_file():continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():continue
                r=json.loads(line)
                if not 2<=r["duration_s"]<=15:continue
                labs={x[2] for x in r["intervals"]}
                for key,(wanted,_,y,partial) in specs.items():
                    if wanted!=dataset or r["utterance_label"]!=y:continue
                    if partial and not {0,1}<=labs:continue
                    if partial and dataset=="HQ-MPSD" and r["category"]!="partial_fake":continue
                    if not partial and r["category"]!="bonafide":continue
                    counts[key]+=1
                    if rng[key].randrange(counts[key])==0:chosen[key]=r
    return {k:{"row":r,"label":specs[k][1],"dataset":specs[k][0]} for k,r in chosen.items()}

def metric_data(report):
    results={}
    for name,ds in report["datasets"].items():
        rows={}
        for alias,m in ds["models"].items():
            u=m["utterance"]; p=m["frame_partial_only"]; f=m["frame_all_annotated"]
            rows[alias]={"auc":u["ranking"]["roc_auc"],"eer":u["ranking"]["eer"],
                         "fixed_accuracy":u["at_0_5"]["accuracy"],"locked_accuracy":u["at_locked_hq_threshold"]["accuracy"],
                         "locked_balanced_accuracy":u["at_locked_hq_threshold"]["balanced_accuracy"],
                         "locked_fpr":u["at_locked_hq_threshold"]["false_positive_rate"],
                         "locked_fnr":u["at_locked_hq_threshold"]["false_negative_rate"],
                         "fixed_partial_f1":p["at_0_5"]["f1"],"locked_partial_f1":p["at_locked_hq_threshold"]["f1"],
                         "partial_ap":p["ranking"]["average_precision"],"locked_frame_f1":f["at_locked_hq_threshold"]["f1"],
                         "macro_iou":m["partial_clip_macro"]["at_locked_hq_threshold"]["mean_iou"]}
        results[name]={"count":ds["evaluated_utterances"],"manipulated":ds["dataset_manifest"]["manipulated"],
                       "annotated_partial_utterances":ds["annotated_partial_utterances"],"models":rows}
    return results

class Analyzer:
    def __init__(self,root):
        self.root=Path(root).resolve()
        if not torch.cuda.is_available():raise RuntimeError("CUDA is unavailable; use the existing working GPU environment.")
        directory=self.root/"results"/"metrics"/"independent_test"
        plan=json.loads((directory/"locked_test_plan.json").read_text(encoding="utf-8"))
        report=json.loads((directory/"independent_test_report.json").read_text(encoding="utf-8"))
        if (report["status"]!="BOTH_INDEPENDENT_TESTS_COMPLETE" or report["plan_fingerprint"]!=plan["fingerprint"]
            or report.get("train_or_threshold_tuning_on_tests") or not report.get("full_test_manifests_evaluated")):
            raise RuntimeError("Completed, consistent Phase 8 reports are required.")
        self.plan=plan; self.spec=plan["models"][ALIAS]
        self.path=self.root/self.spec["path"]
        if (sha256_file(self.path)!=self.spec["sha256"] or report["model_checkpoint_hashes"][ALIAS]!=self.spec["sha256"]):
            raise RuntimeError("Selected checkpoint hash no longer matches Phase 8.")
        self.thresholds=self.spec["thresholds"]
        for ds in report["datasets"].values():
            if ds["models"][ALIAS]["thresholds_locked_from_hq_validation"]!=self.thresholds:
                raise RuntimeError("Thresholds differ from independent test.")
        self.metrics=metric_data(report); self.examples=get_example_rows(self.root)
        self.lock=threading.Lock(); self.model=None; self.enc=None; self.reader=None
        self.device=torch.device("cuda"); self.gpu=torch.cuda.get_device_name(0)

    def status(self):
        return {"status":"ready","loaded":self.model is not None and self.enc is not None,
                "gpu":self.gpu,"model":"Complete refined AdaptiveHybrid","epoch":self.spec["epoch"],
                "checkpoint_sha256":self.spec["sha256"],"encoder":self.plan["encoder"]["model_id"],
                "encoder_revision":self.plan["encoder"]["revision"],"plan_fingerprint":self.plan["fingerprint"],
                "thresholds":self.thresholds,"max_seconds":MAX_SECONDS,"max_bytes":MAX_BYTES,
                "evaluation":self.metrics,"examples":[{"id":k,"label":v["label"],"dataset":v["dataset"],
                       "duration_s":v["row"]["duration_s"],"language":v["row"]["language"]} for k,v in self.examples.items()]}

    def ensure_loaded(self):
        if self.model is not None and self.enc is not None:return
        ck=torch.load(self.path,map_location="cpu",weights_only=True)
        if ck["epoch"]!=self.spec["epoch"] or ck["run"]!=self.spec["run"] or ck["thresholds"]!=self.thresholds or ck["encoder"]!=self.plan["encoder"]:
            raise RuntimeError("Checkpoint metadata differs from locked test plan")
        model=AdaptiveHybrid()
        model.load_state_dict(ck["model"],strict=True)
        model.requires_grad_(False); model.eval().to(self.device); del ck
        meta=self.plan["encoder"]
        enc=Wav2Vec2Model.from_pretrained(meta["model_id"],revision=meta["revision"],local_files_only=True,
                                         torch_dtype=torch.float16).eval()
        rf,hop=receptive_field(enc.config.conv_kernel,enc.config.conv_stride)
        if (rf,hop,enc.config.hidden_size)!=(400,320,1024):raise RuntimeError("Unexpected encoder geometry")
        enc.requires_grad_(False); enc.to(self.device)
        reader=AudioReader(self.root)
        self.model,self.enc,self.reader,self.rf,self.hop=model,enc,reader,rf,hop

    def decode(self,payload):
        if not payload or len(payload)>MAX_BYTES:raise ValueError("File must be between 1 byte and 25 MB.")
        try:
            with sf.SoundFile(io.BytesIO(payload)) as f:
                rate=f.samplerate; frames=f.frames
                if rate<1 or frames<1 or f.channels not in range(1,9):raise ValueError("Empty or unsupported audio.")
                if frames/rate>MAX_SECONDS:raise ValueError(f"Use an audio clip of at most {MAX_SECONDS} seconds.")
                samples=f.read(dtype="float32",always_2d=True)
        except (RuntimeError,OSError) as e:
            raise ValueError("Audio could not be decoded. Try WAV or FLAC; MP3 support depends on libsndfile.") from e
        x=torch.from_numpy(samples.mean(axis=1).copy()).float()
        if not x.numel() or not torch.isfinite(x).all():raise ValueError("Empty or invalid audio samples.")
        if rate!=SAMPLE_RATE:x=torchaudio.functional.resample(x,rate,SAMPLE_RATE)
        return x

    @torch.inference_mode()
    def infer(self,x,name,ref=None):
        if x.numel()==0 or x.numel()/SAMPLE_RATE>MAX_SECONDS:raise ValueError("Use a nonempty recording of at most 30 seconds.")
        if not torch.isfinite(x).all() or x.square().mean().sqrt()<1e-5:raise ValueError("Audio is silent or contains invalid samples; provide speech.")
        # Identical frontend, input normalization and cache-equivalent quantization to Phase 8.
        mel,acoustic,_,t=self.reader.features(x,{"intervals":[]})
        z=(x-x.mean())/x.std(unbiased=False).clamp_min(1e-5)
        left,right,want=aligned_padding(z.numel(),self.rf,self.hop)
        waveform=F.pad(z,(left,right)).unsqueeze(0).to(self.device,dtype=torch.float16)
        ssl=self.enc(input_values=waveform,return_dict=True).last_hidden_state
        if ssl.shape!=(1,t,1024) or want!=t or not torch.isfinite(ssl).all():raise RuntimeError("Encoder output geometry mismatch.")
        ssl=ssl.to(torch.float16).float()
        mel=mel.to(torch.float16).to(self.device,dtype=torch.float32).unsqueeze(0)
        acoustic=acoustic.to(torch.float16).to(self.device,dtype=torch.float32).unsqueeze(0)
        valid=torch.ones((1,t),device=self.device,dtype=torch.bool)
        with torch.autocast(device_type="cuda",dtype=torch.float16):
            f,u,*_=self.model(ssl,mel,acoustic,valid,0.)
        scores=f.float().sigmoid().reshape(t).cpu().numpy()
        utterance=float(u.float().sigmoid().item())
        if not np.isfinite(scores).all() or not np.isfinite(utterance):raise RuntimeError("Nonfinite model output.")
        return build_result(scores,utterance,self.thresholds,x.cpu().numpy(),name,ref)

    def analyze(self,payload=None,name=None,example=None):
        if not self.lock.acquire(blocking=False):raise RuntimeError("Another analysis is running. Please wait.")
        try:
            start=time.perf_counter()
            if example is not None:
                if example not in self.examples:raise ValueError("Unknown example.")
                entry=self.examples[example]; row=entry["row"]
                self.ensure_loaded(); x=self.reader.read(row)
                duration=x.numel()/SAMPLE_RATE
                ref={"dataset":entry["dataset"],"language":row["language"],"reference_label":entry["label"],
                     "regions":reference_regions(row["intervals"],duration),
                     "note":"Deterministic example selected using only reference labels and duration; not model performance."}
                result=self.infer(x,row["utterance_id"].split("/")[-1],ref)
            else:
                x=self.decode(payload); self.ensure_loaded(); result=self.infer(x,name or "audio")
            result["analysis_seconds"]=round(time.perf_counter()-start,2)
            result["model"]="Complete refined AdaptiveHybrid"; result["checkpoint_sha256"]=self.spec["sha256"]
            result["model_plan_fingerprint"]=self.plan["fingerprint"]
            return result
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            raise RuntimeError("GPU memory exceeded. Close other GPU applications or try a shorter clip.") from e
        finally:self.lock.release()
