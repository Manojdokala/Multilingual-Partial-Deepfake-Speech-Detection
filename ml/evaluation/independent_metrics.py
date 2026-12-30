"""Exact streaming ranking/count metrics for held-out scores; no test threshold selection."""
from __future__ import annotations
import numpy as np

class RankCounts:
    def __init__(self): self.neg={}; self.pos={}
    def add(self,y,s):
        y=np.asarray(y); s=np.asarray(s,dtype=np.float32)
        if y.shape!=s.shape or not np.isin(y,[0,1]).all() or not np.isfinite(s).all() or not ((s>=0)&(s<=1)).all():
            raise ValueError("Invalid binary score data")
        for target,d in ((0,self.neg),(1,self.pos)):
            values,counts=np.unique(s[y==target],return_counts=True)
            for score,n in zip(values,counts):
                k=float(score); d[k]=d.get(k,0)+int(n)
    def totals(self):
        return sum(self.neg.values()),sum(self.pos.values())
    def at(self,threshold):
        n,p=self.totals()
        tn=sum(c for s,c in self.neg.items() if s<threshold); fp=n-tn
        tp=sum(c for s,c in self.pos.items() if s>=threshold); fn=p-tp
        recall=tp/p if p else None; specificity=tn/n if n else None
        return {"n":n+p,"tp":tp,"tn":tn,"fp":fp,"fn":fn,
                "accuracy":(tp+tn)/(n+p) if n+p else None,
                "precision":tp/(tp+fp) if tp+fp else 0.0 if n+p else None,
                "recall":recall,"specificity":specificity,
                "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0 if n+p else None,
                "iou":tp/(tp+fp+fn) if tp+fp+fn else None,
                "balanced_accuracy":(recall+specificity)/2 if recall is not None and specificity is not None else None,
                "false_positive_rate":fp/n if n else None,"false_negative_rate":fn/p if p else None}
    def ranking(self):
        n,p=self.totals()
        result={"n":n+p,"positive":p,"negative":n,"prevalence":p/(n+p) if n+p else None,
                "all_positive_accuracy":p/(n+p) if n+p else None,
                "all_positive_f1":2*p/(n+2*p) if n+p else None,"roc_auc":None,"eer":None,"average_precision":None}
        if not n or not p: return result
        keys=sorted(self.neg.keys()|self.pos.keys(),reverse=True)
        tp=np.r_[0,np.cumsum([self.pos.get(k,0) for k in keys],dtype=np.int64)]
        fp=np.r_[0,np.cumsum([self.neg.get(k,0) for k in keys],dtype=np.int64)]
        tpr=tp/p; fpr=fp/n; fnr=1-tpr
        k=int(np.argmin(np.abs(fpr-fnr)))
        prec=np.divide(tp[1:],tp[1:]+fp[1:])
        result.update({"roc_auc":float(np.trapezoid(tpr,fpr)),
                       "eer":float((fpr[k]+fnr[k])/2),
                       "average_precision":float(np.sum(np.diff(tpr)*prec))})
        return result
    def describe(self,locked):
        return {"ranking":self.ranking(),"at_0_5":self.at(.5),"at_locked_hq_threshold":self.at(locked)}

class ModelMetrics:
    def __init__(self,thresholds):
        self.thresholds=thresholds
        self.utt=RankCounts(); self.frames=RankCounts(); self.partial=RankCounts()
        self.by_cat={}; self.by_lang={}
        self.macro={k:[0,0.,0.] for k in ("at_0_5","at_locked_hq_threshold")}
    def add(self,rows,offsets,y,utt,frame):
        truth=np.array([r["utterance_label"] for r in rows],dtype=np.int8)
        cat=np.array([r["category"] for r in rows])
        lang=np.array([r["language"] for r in rows])
        partial=cat=="partial_fake"
        lens=np.diff(offsets)
        known=y>=0; part_frame=np.repeat(partial,lens)&known
        self.utt.add(truth,utt); self.frames.add(y[known],frame[known]); self.partial.add(y[part_frame],frame[part_frame])
        for key in set(cat.tolist()):
            mask=cat==key; d=self.by_cat.setdefault(key,RankCounts()); d.add(truth[mask],utt[mask])
        for key in set(lang.tolist()):
            mask=lang==key
            fm=np.repeat(mask,lens)&known; pm=fm&part_frame
            d=self.by_lang.setdefault(key,(RankCounts(),RankCounts(),RankCounts()))
            d[0].add(truth[mask],utt[mask]); d[1].add(y[fm],frame[fm]); d[2].add(y[pm],frame[pm])
        # Macro IoU/F1 over annotated partial clips with >=1 positive frame.
        # Unknown frames excluded; no predicted-positive frame yields IoU/F1 zero.
        starts=offsets[:-1]; pos=np.add.reduceat((y==1).astype(np.int64),starts)
        use=partial&(pos>0)
        for k,threshold in (("at_0_5",.5),("at_locked_hq_threshold",self.thresholds["partial_frame_max_f1"])):
            pred=(frame>=threshold)&known
            tp=np.add.reduceat(((y==1)&pred).astype(np.int64),starts)
            pp=np.add.reduceat(pred.astype(np.int64),starts)
            iou=tp[use]/(pos[use]+pp[use]-tp[use]); f1=2*tp[use]/(pos[use]+pp[use])
            acc=self.macro[k]; acc[0]+=int(use.sum()); acc[1]+=float(iou.sum()); acc[2]+=float(f1.sum())
    def report(self):
        ut=self.thresholds["utterance_eer"]; ft=self.thresholds["partial_frame_max_f1"]
        return {"thresholds_locked_from_hq_validation":self.thresholds,
                "utterance":self.utt.describe(ut),"frame_all_annotated":self.frames.describe(ft),
                "frame_partial_only":self.partial.describe(ft),
                "partial_clip_macro":{k:{"n":v[0],"mean_iou":v[1]/v[0] if v[0] else None,
                                         "mean_f1":v[2]/v[0] if v[0] else None} for k,v in self.macro.items()},
                "per_category_utterance":{k:v.describe(ut) for k,v in sorted(self.by_cat.items())},
                "per_language":{k:{"utterance":v[0].describe(ut),"frame_all_annotated":v[1].describe(ft),
                                   "frame_partial_only":v[2].describe(ft)} for k,v in sorted(self.by_lang.items())}}
