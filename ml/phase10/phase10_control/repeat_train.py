"""Phase 10B: add seeds 43/44 to the three already selected seed-42 methods.
No test audio, predictions or test labels are read, and no test thresholds are tuned.
"""
from __future__ import annotations
import argparse,json,math,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from models.adaptive_hybrid import AdaptiveHybrid
from models.logmel_tcn import LogMelTCN
from training.hybrid_data import CachedPilot,collate as hybrid_collate
from training.data import collate as baseline_collate
from training.expanded_selection import atomic_json
from training.localization_loss import partial_localization_loss,BALANCED_BCE_WEIGHT,DICE_WEIGHT
from training.expanded_eval import evaluate,move,outputs
from training.train_expanded import seed_all,task_loss,checkpoint,cpu_state,BaselineCache
from training.train_ablation import compact
from phase10_control.model import SSLOnlyControl
from phase10_control.protocol import source_info,verify_cache_targets,EXPECTED,REQUIRED_OBJECTIVE,file_hash,read_json,EXPECTED_PLAN
from phase10_control.repeat_protocol import verify_phase10a,summarize_model,paired_differences,SEEDS,VARIANTS,VERSION,CONTROL_HASH

def paths(root,variant,seed):
    name=f"{variant}_seed{seed}"
    return root/"checkpoints/phase10/repeats"/name,root/"results/metrics/phase10/repeats"/(name+"_report.json")

def make_run(variant,seed,plan,criterion,original,source_sha,environment):
    baseline=variant=="logmel_baseline"
    loss={"original_task":1., "language":0., "partial_balanced_bce":0., "partial_dice":0.} if baseline else REQUIRED_OBJECTIVE
    return {**EXPECTED,"seed":seed,"variant":variant,"version":VERSION,"fingerprint":plan["fingerprint"],
            "criterion":criterion,"loss_weights":loss,"original_plan":EXPECTED_PLAN,
            "original_checkpoints":original,"ssl_only_seed42_hash":CONTROL_HASH,
            "source_sha256":source_sha,"environment":environment,
            "selection_data_only":"HQ-MPSD train/validation"}

def completed_report(ck,path,run):
    if not path.exists(): return None
    report=read_json(path)
    if report.get("run")!=run:
        raise RuntimeError(f"Existing experiment settings differ; preserved: {path}")
    if report["status"]!="VALIDATION_COMPLETE":
        return None
    if file_hash(ck/"best.pt")!=report["best_checkpoint_sha256"]:
        raise RuntimeError(f"Saved checkpoint hash differs: {ck}")
    if [h["epoch"] for h in report["history"]]!=list(range(1,run["epochs"]+1)):
        raise RuntimeError(f"Completed report lacks full history: {path}")
    return report

def experiment(root,sets,plan,cache,encoder,run):
    variant=run["variant"];seed=run["seed"];baseline=variant=="logmel_baseline"
    ck,path=paths(root,variant,seed);ck.mkdir(parents=True,exist_ok=True)
    prev=completed_report(ck,path,run)
    if prev is not None:
        print(f"Already completed: {variant}, seed {seed}",flush=True);return prev
    device=torch.device("cuda");seed_all(seed)
    model=(LogMelTCN() if baseline else AdaptiveHybrid() if variant=="complete_refined" else SSLOnlyControl()).to(device)
    active=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(active,lr=run["lr"],weight_decay=run["weight_decay"])
    scaler=torch.amp.GradScaler("cuda",enabled=True)
    dataset_cls,collate=(BaselineCache,baseline_collate) if baseline else (CachedPilot,hybrid_collate)
    tr=dataset_cls(sets["train"],cache);va=dataset_cls(sets["validation"],cache)
    bs=run["batch_size"];acc=run["accumulate"];epochs=run["epochs"]
    val=DataLoader(va,batch_size=bs,shuffle=False,num_workers=0,collate_fn=collate)
    pos=sum(r["utterance_label"] for r in sets["train"]);neg=len(tr)-pos
    if not pos or not neg:raise RuntimeError("Both utterance classes required.")
    pw=torch.tensor(neg/pos,device=device);mode="baseline" if baseline else variant
    last=ck/"last.pt";history=[];best_key=(-float("inf"),-float("inf"));best_epoch=0;best_state=None
    if last.exists():
        state=torch.load(last,map_location="cpu",weights_only=True)
        if state["run"]!=run:raise RuntimeError(f"Resume settings differ: {last}")
        model.load_state_dict(state["model"],strict=True);opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"]);history=state["history"]
        best_state=state["best_model"];best_key=tuple(state["best_key"]);best_epoch=state["best_epoch"]
        if [r["epoch"] for r in history]!=list(range(1,len(history)+1)) or len(history)>epochs:
            raise RuntimeError("Invalid resume history.")
        del state
    elif path.exists():
        raise RuntimeError("Training report exists but resume checkpoint is missing; preserve old files.")
    print(f"{variant} seed {seed}: {len(history)}/{epochs} epochs complete",flush=True)
    params={"total_stored":sum(p.numel() for p in model.parameters()),"active_trainable":sum(p.numel() for p in active)}
    started=time.time()
    for epoch in range(len(history)+1,epochs+1):
        seed_all(seed+epoch)
        train=DataLoader(tr,batch_size=bs,shuffle=True,num_workers=0,collate_fn=collate,
                         generator=torch.Generator().manual_seed(seed+epoch))
        model.train();opt.zero_grad(set_to_none=True);running=0.;partials=0;start=time.time()
        for i,b in enumerate(train,1):
            b=move(b,device);progress=((epoch-1)*len(train)+i)/(epochs*len(train))
            grl=2/(1+math.exp(-6*progress))-1
            with torch.autocast(device_type="cuda",dtype=torch.float16):
                f,u,l=outputs(model,b,mode,grl)
                task=task_loss(f,u,b,pw);total=task
                if not baseline:
                    bal,dice,n=partial_localization_loss(f,b)
                    total=task+.1*F.cross_entropy(l.float(),b["language_id"])+BALANCED_BCE_WEIGHT*bal+DICE_WEIGHT*dice
                    partials+=n
            if not torch.isfinite(total):raise RuntimeError("Nonfinite training loss.")
            group_size=min(acc,len(train)-((i-1)//acc)*acc)
            scaler.scale(total/group_size).backward()
            if i%acc==0 or i==len(train):
                scaler.unscale_(opt);nn.utils.clip_grad_norm_(active,5.)
                scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
            running+=float(total.detach())
            if i%100==0 or i==len(train):
                print(f"{variant}, seed {seed}, epoch {epoch}/{epochs}: {i}/{len(train)} batches | loss {running/i:.4f}",flush=True)
        if not baseline and partials==0:raise RuntimeError("No usable partial annotations.")
        m=evaluate(model,val,device,mode,task_loss,pw)
        rec={"epoch":epoch,"train_mean_loss":running/len(train),"trained_annotated_partial_clips":partials,
             "elapsed_seconds":round(time.time()-start,2),"validation":m}
        history.append(rec);key=(m["at_0_5"]["partial_frame_average_precision"],-m["mean_batch_task_loss"])
        if key>best_key:best_key=key;best_epoch=epoch;best_state=cpu_state(model)
        checkpoint(last,{"run":run,"model":cpu_state(model),"optimizer":opt.state_dict(),"scaler":scaler.state_dict(),
                         "history":history,"best_model":best_state,"best_key":list(best_key),"best_epoch":best_epoch})
        atomic_json(path,{"status":"TRAINING","run":run,"history":history,"best_epoch":best_epoch,"parameters":params})
        print(json.dumps(rec,indent=2),flush=True)
    if best_state is None:raise RuntimeError("No selected checkpoint.")
    model.load_state_dict(best_state,strict=True)
    final=evaluate(model,val,device,mode,task_loss,pw,calibrate=True)
    best=ck/"best.pt"
    checkpoint(best,{"model":best_state,"model_name":model.__class__.__name__,"epoch":best_epoch,"run":run,
                     "encoder":encoder,"thresholds":final["thresholds"],"validation_metrics":final,
                     "hq_numeric_mapping_provisional":True})
    report={"status":"VALIDATION_COMPLETE","run":run,"history":history,"best_epoch":best_epoch,"selected_validation":final,
            "elapsed_this_run_seconds":round(time.time()-started,2),"parameters":params,
            "best_checkpoint_sha256":file_hash(best),"hq_internal_test_used":False,"partialspoof_test_used":False}
    atomic_json(path,report)
    del model,opt,scaler;torch.cuda.empty_cache()
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--seed",type=int,choices=(43,44),action="append")
    a=p.parse_args();root=a.root.resolve();requested=sorted(set(a.seed or [43,44]))
    if not torch.cuda.is_available():raise SystemExit("CUDA unavailable; use the working project environment.")
    if BALANCED_BCE_WEIGHT!=REQUIRED_OBJECTIVE["partial_balanced_bce"] or DICE_WEIGHT!=REQUIRED_OBJECTIVE["partial_dice"]:
        raise RuntimeError("Original objective changed.")
    sets,plan,cache,enc,phase6,original=source_info(root)
    phase10a_report,phase10a_control=verify_phase10a(root,plan,enc,original,compact)
    pkg=Path(__file__).resolve().parent
    source_sha={k.replace("\\","/"):v for k,v in phase10a_control["run"]["source_sha256"].items()}
    source_sha.update({x:file_hash(pkg/x) for x in ("repeat_protocol.py","repeat_train.py")})
    env={"python":sys.version,"torch":str(torch.__version__),"cuda":torch.version.cuda,
         "numpy":np.__version__,"gpu":torch.cuda.get_device_name(0)}
    if env!=phase10a_control["run"]["environment"]:
        raise RuntimeError("Current environment differs from Phase 10A. Preserve existing environment; send this error.")
    seeds={v:{42:phase10a_report["models"][v]} for v in VARIANTS}
    if seeds["logmel_baseline"][42]!=compact(phase6["models"]["baseline"]) or seeds["complete_refined"][42]!=compact(phase6["models"]["refined"]):
        raise RuntimeError("Seed 42 reference summaries differ from original reports.")
    checkpoint_records={
        "logmel_baseline":{42:original["baseline"]},
        "complete_refined":{42:original["complete_refined"]},
        "xlsr_only_control":{42:{"sha256":CONTROL_HASH,"path":"checkpoints/phase10/ssl_only_seed42/best.pt",
                                 "epoch":phase10a_control["best_epoch"]}}}
    runs={(v,s):make_run(v,s,plan,phase6["models"]["refined"]["run"]["criterion"],original,source_sha,env)
          for s in (43,44) for v in VARIANTS}
    def add(v,s,r):
        ck,_=paths(root,v,s)
        seeds[v][s]=compact(r)
        checkpoint_records[v][s]={"sha256":r["best_checkpoint_sha256"],"path":(ck/"best.pt").relative_to(root).as_posix(),"epoch":r["best_epoch"]}
    for (v,s),run in runs.items():
        ck,path=paths(root,v,s);old=completed_report(ck,path,run)
        if old is not None:add(v,s,old)
    summary=root/"results/metrics/phase10/phase10b_validation_summary.json"
    def save():
        complete=all(sorted(seeds[v])==list(SEEDS) for v in VARIANTS)
        report={"status":"PHASE10B_VALIDATION_COMPLETE" if complete else "PHASE10B_IN_PROGRESS",
                "version":VERSION,"selection":plan,"encoder":enc,"source_sha256":source_sha,
                "hq_internal_test_used":False,"partialspoof_test_used":False,"existing_phase8_results_already_seen":True,
                "planned_seeds":list(SEEDS),"completed_seeds":{v:sorted(seeds[v]) for v in VARIANTS},
                "individual_seed_metrics":{v:{str(s):m for s,m in sorted(seeds[v].items())} for v in VARIANTS},
                "validation_mean_sample_std":{v:summarize_model(seeds[v]) for v in VARIANTS},
                "paired_complete_minus_xlsr":paired_differences(seeds["complete_refined"],seeds["xlsr_only_control"]),
                "paired_complete_minus_logmel":paired_differences(seeds["complete_refined"],seeds["logmel_baseline"]),
                "checkpoints":{v:{str(s):rec for s,rec in sorted(checkpoint_records[v].items())} for v in VARIANTS},
                "note":"Independent random initializations on the identical fixed source split. Sample SD, not a confidence interval. Thresholds are validation-derived. These are not independent test results. All seeds retained; no cherry-picking."}
        atomic_json(summary,report);return report
    save()
    if any(s not in seeds[v] for s in requested for v in VARIANTS):
        print("Verifying cached source targets. Test recordings are not read.",flush=True)
        verify_cache_targets(sets,cache)
    for s in requested:
        for v in VARIANTS:
            if s in seeds[v]:continue
            print(f"\n=== Phase 10B {v}, seed {s} ===",flush=True)
            add(v,s,experiment(root,sets,plan,cache,enc,runs[v,s]));save()
    print(json.dumps(save(),indent=2),flush=True)
    print("Upload:",summary,flush=True)

if __name__=="__main__":main()
