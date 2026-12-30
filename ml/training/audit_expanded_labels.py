"""Read-only local audit of HQ annotation documentation and paired training waveforms.
This diagnostic never changes the mapping or treats correlation as author verification.
"""
import argparse,io,json,random,zipfile,re
from pathlib import Path,PurePosixPath
from collections import defaultdict
import numpy as np
import soundfile as sf
from training.expanded_selection import read_rows,atomic_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    a=p.parse_args(); root=a.root.resolve()
    rows=read_rows(root,"train")
    archives={}
    def archive(r):
        f=root/r["archive_path"]
        if f not in archives: archives[f]=zipfile.ZipFile(f)
        return archives[f]
    def read(r):
        if r["archive_path"]:
            with archive(r).open(r["member"]) as f:
                y,rate=sf.read(io.BytesIO(f.read()),dtype="float32",always_2d=True)
        else: y,rate=sf.read(root/r["audio_path"],dtype="float32",always_2d=True)
        return y.mean(axis=1),rate

    documents={}
    for lang in ("English","German","Spanish"):
        r=next(r for r in rows if r["language"]==lang)
        z=archive(r); found=[]
        for member in z.infolist():
            name=PurePosixPath(member.filename).name.lower()
            if member.file_size>200000 or not name.endswith((".txt",".md",".csv",".json")):
                continue
            if not any(key in name for key in ("readme","description","metadata","guide","label_map","license","annotation")):
                continue
            with z.open(member) as f:
                content=f.read(200001).decode("utf-8",errors="replace")
            lines=[line[:400] for line in content.splitlines()
                   if re.search(r"label|bonafide|bona.fide|transition|spoof|frame",line,re.I)]
            found.append({"member":member.filename,"potential_mapping_lines":lines[:30]})
        documents[lang]=found[:10]
    bona=defaultdict(list)
    for r in rows:
        if r["category"]=="bonafide": bona[r["source_id"]].append(r)
    evidence={}
    for lang in ("German","Spanish"):
        candidates=[r for r in rows if r["language"]==lang and r["category"]=="partial_fake"
                    and r["intervals"] and r["source_id"] in bona]
        random.Random(42).shuffle(candidates)
        results=[]
        for r in candidates[:80]:
            references=sorted(bona[r["source_id"]],key=lambda b:abs(b["duration_s"]-r["duration_s"]))
            ref=references[0]
            if abs(ref["duration_s"]-r["duration_s"])>.06: continue
            x,sr=read(r); y,yr=read(ref)
            if sr!=yr or abs(len(x)-len(y))>round(.06*sr): continue
            n=min(len(x),len(y))
            corr={0:[],1:[]}
            # Compare waveform shape on the common timeline, excluding transitions and silent blocks.
            for start,end,lab in r["intervals"]:
                if lab not in (0,1): continue
                a0=max(0,round((start+.03)*sr)); b0=min(n,round((end-.03)*sr))
                step=max(1,round(.03*sr))
                for k in range(a0,b0-step+1,step):
                    u=x[k:k+step].astype("float64"); v=y[k:k+step].astype("float64")
                    u-=u.mean(); v-=v.mean()
                    d=np.linalg.norm(u)*np.linalg.norm(v)
                    if d>1e-6: corr[int(lab)].append(float(np.dot(u,v)/d))
            if min(len(corr[0]),len(corr[1]))<3: continue
            results.append({"partial_id":r["utterance_id"],"bonafide_id":ref["utterance_id"],
                            "median_corr_manifest_label_0":float(np.median(corr[0])),
                            "median_corr_manifest_label_1":float(np.median(corr[1])),
                            "n_blocks_0":len(corr[0]),"n_blocks_1":len(corr[1])})
            if len(results)>=20: break
        diff=[r["median_corr_manifest_label_0"]-r["median_corr_manifest_label_1"] for r in results]
        evidence[lang]={"pairs":len(results),"median_pair_difference_0_minus_1":float(np.median(diff)) if diff else None,
                        "pairs_label0_more_correlated":sum(x>0 for x in diff),"details":results}
    for z in archives.values(): z.close()
    report={"status":"DIAGNOSTIC_ONLY","training_manifest_only":True,
            "hq_mapping_in_use":{"0":"bonafide","1":"fake","-1":"masked (native 2 or other unknown)"},
            "note":"Metadata excerpts and correlation are supporting evidence, not definitive numeric-code verification. Signal alignment, synthesis and noise can affect correlation. Do not automatically invert labels.",
            "archive_documentation":documents,"paired_waveform_evidence":evidence}
    path=root/"results"/"metrics"/"expanded_hq"/"hq_label_audit.json"
    atomic_json(path,report)
    print("HQ annotation audit:",path,flush=True)
if __name__=="__main__": main()
