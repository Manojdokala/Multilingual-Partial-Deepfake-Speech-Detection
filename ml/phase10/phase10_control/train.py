"""Phase 10A source-only control. No test prediction or test-tuned model selection."""
from __future__ import annotations
import argparse,json,math,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from training.hybrid_data import CachedPilot,collate
from training.expanded_selection import atomic_json
from training.localization_loss import partial_localization_loss,BALANCED_BCE_WEIGHT,DICE_WEIGHT
from training.expanded_eval import evaluate,move,outputs
from training.train_expanded import seed_all,task_loss,checkpoint,cpu_state
from training.train_ablation import compact
from phase10_control.model import SSLOnlyControl
from phase10_control.protocol import source_info,verify_cache_targets,VERSION,DESCRIPTION,EXPECTED,REQUIRED_OBJECTIVE,EXPECTED_PLAN,file_hash,read_json

VARIANT="ssl_only_seed42"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    a=p.parse_args(); root=a.root.resolve()
    if not torch.cuda.is_available(): raise SystemExit("CUDA unavailable; use your existing working venv.")
    if BALANCED_BCE_WEIGHT!=REQUIRED_OBJECTIVE["partial_balanced_bce"] or DICE_WEIGHT!=REQUIRED_OBJECTIVE["partial_dice"]:
        raise RuntimeError("Existing localization objective does not match Phase 6.")
    sets,plan,cache,encoder,phase6,original=source_info(root)
    ck=root/"checkpoints/phase10"/VARIANT; ck.mkdir(parents=True,exist_ok=True)
    report_path=root/"results/metrics/phase10"/(VARIANT+"_report.json")
    summary_path=report_path.parent/"phase10a_validation_comparison.json"
    src=Path(__file__).resolve().parent
    source_files=[src/"protocol.py",src/"model.py",src/"train.py",
                  root/"models/adaptive_hybrid.py",root/"training/train_expanded.py",
                  root/"training/expanded_eval.py",root/"training/hybrid_data.py",root/"training/expanded_selection.py",
                  root/"training/localization_loss.py",root/"training/metrics.py",root/"training/localization_metrics.py",
                  root/"training/train_ablation.py",root/"training/hybrid_selection.py",root/"preprocessing/frame_alignment.py"]
    versions={"python":sys.version,"torch":str(torch.__version__),"cuda":torch.version.cuda,
              "numpy":np.__version__,"gpu":torch.cuda.get_device_name(0)}
    run={**EXPECTED,"variant":VARIANT,"version":VERSION,"fingerprint":plan["fingerprint"],
         "criterion":phase6["models"]["refined"]["run"]["criterion"],"description":DESCRIPTION,
         "loss_weights":REQUIRED_OBJECTIVE,"original_plan":EXPECTED_PLAN,"original_checkpoint_hashes":original,
         "source_sha256":{str(x.name if x.parent==src else x.relative_to(root)):file_hash(x) for x in source_files},
         "environment":versions,"selection_data_only":"HQ-MPSD train/validation"}
    def write_summary(report):
        vals={"logmel_baseline":compact(phase6["models"]["baseline"]),
              "complete_refined":compact(phase6["models"]["refined"]),
              "xlsr_only_control":compact(report)}
        out={"status":"PHASE10A_VALIDATION_COMPLETE","selection":plan,"encoder":encoder,"run":run,
             "same_train_validation_ids":True,"hq_internal_test_used":False,"partialspoof_test_used":False,
             "existing_phase8_results_already_seen":True,
             "note":"Source validation comparisons only; thresholds are validation-derived, hence calibration metrics on the same split are optimistic. No new test scores. HQ labels are provisional.",
             "models":vals,"ssl_control_checkpoint_sha256":report["best_checkpoint_sha256"],
             "next":"Send this report to review before a separately versioned test evaluation and repeated-seed experiments."}
        atomic_json(summary_path,out)
        print(json.dumps(out,indent=2),flush=True)
        print("Phase 10A complete:",summary_path,flush=True)
    if report_path.exists():
        prev=read_json(report_path)
        if prev.get("run")!=run: raise RuntimeError("Existing Phase 10A run metadata differs; existing files preserved.")
        if prev.get("status")=="VALIDATION_COMPLETE":
            if file_hash(ck/"best.pt")!=prev["best_checkpoint_sha256"]:
                raise RuntimeError("Completed Phase 10A checkpoint differs from report.")
            write_summary(prev);return
    print("Checking source cache targets against verified HQ manifests. No test data used.",flush=True)
    cache_audit=verify_cache_targets(sets,cache)
    device=torch.device("cuda")
    seed_all(EXPECTED["seed"])
    model=SSLOnlyControl().to(device)
    active=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(active,lr=EXPECTED["lr"],weight_decay=EXPECTED["weight_decay"])
    scaler=torch.amp.GradScaler("cuda",enabled=True)
    tr=CachedPilot(sets["train"],cache);va=CachedPilot(sets["validation"],cache)
    bs=EXPECTED["batch_size"];acc=EXPECTED["accumulate"];epochs=EXPECTED["epochs"];seed=EXPECTED["seed"]
    val=DataLoader(va,batch_size=bs,shuffle=False,num_workers=0,collate_fn=collate)
    pos=sum(r["utterance_label"] for r in sets["train"]);neg=len(tr)-pos
    if not pos or not neg:raise RuntimeError("Both utterance classes required.")
    pw=torch.tensor(neg/pos,device=device)
    last=ck/"last.pt";history=[];best_key=(-float("inf"),-float("inf"));best_epoch=0;best_state=None
    if last.exists():
        state=torch.load(last,map_location="cpu",weights_only=True)
        if state["run"]!=run: raise RuntimeError("Resume metadata differs; old Phase 10A checkpoints preserved.")
        model.load_state_dict(state["model"],strict=True);optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"]);history=state["history"]
        best_state=state["best_model"];best_key=tuple(state["best_key"]);best_epoch=state["best_epoch"]
        if [h["epoch"] for h in history]!=list(range(1,len(history)+1)) or len(history)>epochs:
            raise RuntimeError("Invalid resume history.")
        del state
        print(f"Resuming after {len(history)}/{epochs} completed epochs.",flush=True)
    else:
        print("Training new frozen SSL-only control from scratch.",flush=True)
    params={"total_stored":sum(p.numel() for p in model.parameters()),"active_trainable":sum(p.numel() for p in active)}
    print("Head parameters:",params,flush=True)
    started=time.time()
    for epoch in range(len(history)+1,epochs+1):
        seed_all(seed+epoch)
        train=DataLoader(tr,batch_size=bs,shuffle=True,num_workers=0,collate_fn=collate,
                         generator=torch.Generator().manual_seed(seed+epoch))
        model.train();optimizer.zero_grad(set_to_none=True);running=0.;partials=0;start=time.time()
        for i,b in enumerate(train,1):
            b=move(b,device)
            progress=((epoch-1)*len(train)+i)/(epochs*len(train))
            grl=2/(1+math.exp(-6*progress))-1
            with torch.autocast(device_type="cuda",dtype=torch.float16):
                f,u,l=outputs(model,b,VARIANT,grl)
                task=task_loss(f,u,b,pw)
                bal,dice,n=partial_localization_loss(f,b)
                total=task+.1*F.cross_entropy(l.float(),b["language_id"])+BALANCED_BCE_WEIGHT*bal+DICE_WEIGHT*dice
                partials+=n
            if not torch.isfinite(total):raise RuntimeError("Nonfinite loss: check source feature cache.")
            group_size=min(acc,len(train)-((i-1)//acc)*acc)
            scaler.scale(total/group_size).backward()
            if i%acc==0 or i==len(train):
                scaler.unscale_(optimizer);nn.utils.clip_grad_norm_(active,5.)
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
            running+=float(total.detach())
            if i%100==0 or i==len(train):
                print(f"SSL control epoch {epoch}/{epochs}: {i}/{len(train)} batches | loss {running/i:.4f}",flush=True)
        if partials==0:raise RuntimeError("No usable partial annotations.")
        metrics=evaluate(model,val,device,VARIANT,task_loss,pw)
        rec={"epoch":epoch,"train_mean_loss":running/len(train),"trained_annotated_partial_clips":partials,
             "elapsed_seconds":round(time.time()-start,2),"validation":metrics}
        history.append(rec)
        key=(metrics["at_0_5"]["partial_frame_average_precision"],-metrics["mean_batch_task_loss"])
        if key>best_key:best_key=key;best_epoch=epoch;best_state=cpu_state(model)
        checkpoint(last,{"run":run,"model":cpu_state(model),"optimizer":optimizer.state_dict(),"scaler":scaler.state_dict(),
                         "history":history,"best_model":best_state,"best_key":list(best_key),"best_epoch":best_epoch})
        atomic_json(report_path,{"status":"TRAINING","run":run,"history":history,"best_epoch":best_epoch,
                                 "parameters":params,"cache_target_audit":cache_audit})
        print(json.dumps(rec,indent=2),flush=True)
    if best_state is None:raise RuntimeError("No selected checkpoint.")
    model.load_state_dict(best_state,strict=True)
    final=evaluate(model,val,device,VARIANT,task_loss,pw,calibrate=True)
    best=ck/"best.pt"
    checkpoint(best,{"model":best_state,"model_name":"SSLOnlyControl","epoch":best_epoch,"run":run,"encoder":encoder,
                     "thresholds":final["thresholds"],"validation_metrics":final,"hq_numeric_mapping_provisional":True})
    report={"status":"VALIDATION_COMPLETE","run":run,"history":history,"best_epoch":best_epoch,"selected_validation":final,
            "elapsed_this_run_seconds":round(time.time()-started,2),"parameters":params,"cache_target_audit":cache_audit,
            "best_checkpoint_sha256":file_hash(best),"hq_internal_test_used":False,"partialspoof_test_used":False}
    atomic_json(report_path,report);write_summary(report)
    del model,optimizer,scaler;torch.cuda.empty_cache()

if __name__=="__main__":main()
