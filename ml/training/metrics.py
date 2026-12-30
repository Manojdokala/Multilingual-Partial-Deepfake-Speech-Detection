"""Small dependency-free (NumPy) binary metrics. Positive class = manipulated."""
import numpy as np

def roc_metrics(target, score):
    y=np.asarray(target,dtype=np.int64).reshape(-1)
    s=np.asarray(score,dtype=np.float64).reshape(-1)
    if len(y)!=len(s) or not len(y) or not np.isfinite(s).all() or not np.isin(y,[0,1]).all():
        raise ValueError("Invalid ROC inputs")
    p=int(y.sum()); n=len(y)-p
    if not p or not n: return {"roc_auc":None,"eer":None,"eer_threshold":None}
    idx=np.argsort(-s,kind="stable"); s=s[idx]; y=y[idx]
    ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
    tp=np.r_[0,np.cumsum(y)[ends]]
    fp=np.r_[0,(ends+1)-np.cumsum(y)[ends]]
    tpr=tp/p; fpr=fp/n
    thresholds=np.r_[np.nextafter(s[0],np.inf),s[ends]]
    fnr=1-tpr
    k=int(np.argmin(np.abs(fpr-fnr)))
    return {"roc_auc":float(np.trapezoid(tpr,fpr)),
            "eer":float((fpr[k]+fnr[k])/2),
            "eer_threshold":float(thresholds[k])}

def binary_metrics(target,score,threshold=.5):
    y=np.asarray(target,dtype=np.int64); pred=np.asarray(score)>=threshold
    if not len(y): return {"n":0,"f1":None,"accuracy":None}
    tp=int(((y==1)&pred).sum()); fp=int(((y==0)&pred).sum())
    fn=int(((y==1)&~pred).sum()); tn=int(((y==0)&~pred).sum())
    return {"n":len(y),"f1":2*tp/max(1,2*tp+fp+fn),"accuracy":(tp+tn)/len(y),
            "precision":tp/max(1,tp+fp),"recall":tp/max(1,tp+fn),
            "tp":tp,"tn":tn,"fp":fp,"fn":fn}
