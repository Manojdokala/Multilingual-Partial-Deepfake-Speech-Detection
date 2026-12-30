"""Build disk-efficient manifests from the observed HQ-MPSD ZIPs and PartialSpoof v1.2 evaluation.
No source audio is extracted, copied, modified or uploaded.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import statistics
import tarfile
import tempfile
import wave
import zipfile

LANGS = ("English", "German", "Spanish")
LABEL_ARCHIVE_MD5 = "c2bf6638e59ec7a5cf93c4a510fe4efe"
SEED = 42

@dataclass
class AudioRecord:
    dataset: str
    utterance_id: str
    language: str
    speaker_id: str | None
    source_id: str
    split: str
    category: str
    audio_path: str | None
    archive_path: str | None
    member: str | None
    sample_rate: int
    duration_s: float
    utterance_label: int
    intervals: list[list]
    annotation_source: str

def rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()

def norm(v: str) -> str:
    return re.sub(r"[^a-z0-9]", "", v.lower())

def flac_header(raw: bytes) -> tuple[int, float]:
    if len(raw) < 42 or raw[:4] != b"fLaC" or raw[4] & 127 != 0:
        raise ValueError("FLAC STREAMINFO missing")
    bits = int.from_bytes(raw[18:26], "big")
    sample_rate = bits >> 44
    samples = bits & ((1 << 36)-1)
    if sample_rate <= 0 or samples <= 0:
        raise ValueError("invalid FLAC duration")
    return sample_rate, samples / sample_rate

def wav_header(path: Path) -> tuple[int, float]:
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        frames = w.getnframes()
        if rate <= 0 or frames <= 0:
            raise ValueError("invalid WAV duration")
        return rate, frames / rate

def category(member: str) -> str | None:
    for part in reversed(PurePosixPath(member).parts[:-1]):
        p = norm(part)
        if p in {"bonafide","bonafidenoisy","real","realnoisy","genuine","genuinenoisy"}:
            return "bonafide"
        if p in {"partialfake","partialfakeclean","partialfakenoisy","partialdeepfake","partialdeepfakeclean","partialdeepfakenoisy","partialspoof","partialspoofclean","partialspoofnoisy"}:
            return "partial_fake"
        if p in {"fullfake","fullfakenoisy","fullyfake","fullyfakenoisy","fulldeepfake","fulldeepfakenoisy","fullydeepfake","fullydeepfakenoisy","fake","deepfake","spoof","fakenoisy"}:
            return "full_fake"
    return None

def source_speaker(member: str, language: str) -> tuple[str, str]:
    stem = PurePosixPath(member).stem
    match = re.fullmatch(r"([0-9]+(?:_[0-9]+){2,})(?:_[A-Za-z][A-Za-z0-9_-]*)?", stem)
    if not match:
        raise ValueError(f"Unrecognized MLS-style ID: {stem}")
    source = match.group(1)
    return language + ":" + source, "MLS:" + source.split("_")[0]

def read_hq_labels(z: zipfile.ZipFile) -> dict[str, str]:
    names = [n for n in z.namelist() if PurePosixPath(n).name.casefold() == "frame_level_label.txt"]
    if not names:
        return {}
    if len(names) != 1:
        raise ValueError("Multiple frame-level label files; inspect manually")
    result = {}
    with z.open(names[0]) as f:
        for line in io.TextIOWrapper(f, encoding="utf-8-sig"):
            if not line.strip():
                continue
            parts = line.strip().split("|", 1)
            if len(parts) != 2:
                raise ValueError(f"Invalid label row in {names[0]}")
            name, labels = PurePosixPath(parts[0].strip()).stem, parts[1].strip()
            if not labels or not set(labels) <= {"0","1","2"}:
                raise ValueError(f"Unknown HQ-MPSD labels for {name}")
            if name in result and result[name] != labels:
                raise ValueError(f"Conflicting annotations: {name}")
            result[name] = labels
    return result

def rle_intervals(labels, hop: float, duration: float, tolerance: float) -> list[list]:
    """Convert frame labels to [start,end,label]; do not invent labels for uncovered tail."""
    labels = list(labels)
    if not labels:
        raise ValueError("empty labels")
    if abs(len(labels)*hop-duration) > tolerance + 1e-8:
        raise ValueError(f"annotation duration {len(labels)*hop:.4f}s vs audio {duration:.4f}s")
    out = []
    start = 0
    for i in range(1, len(labels)+1):
        if i == len(labels) or labels[i] != labels[start]:
            a, b = min(start*hop,duration), min(i*hop,duration)
            if b > a:
                out.append([round(a, 7), round(b, 7), int(labels[start])])
            start = i
    return out

def hq_label_match(member: str, labels: dict[str,str]) -> tuple[str | None, str]:
    stem = PurePosixPath(member).stem
    label = labels.get(stem)
    if label is not None:
        return label, "hq_frame30ms"
    if stem.endswith("_pn"):
        return labels.get(stem[:-3] + "_p"), "hq_frame30ms_matched_noisy"
    return None, "missing_partial_frame_labels"

def variant(member: str) -> str:
    parts = [norm(s) for s in PurePosixPath(member).parts[:-1]]
    if any("noisy" in part for part in parts):
        return "noisy"
    if any("clean" in part for part in parts):
        return "clean"
    return "unspecified"

def hq_intervals(member: str, cat: str, labels: dict[str,str], duration: float):
    if cat == "bonafide":
        return [[0, round(duration,7), 0]], "folder_bonafide"
    if cat == "full_fake":
        return [[0, round(duration,7), 1]], "folder_full_fake"
    label, src = hq_label_match(member, labels)
    if label is None:
        return [], "missing_partial_frame_labels"
    if "1" not in label or "0" not in label:
        return [], "inconsistent_partial_frame_labels"
    try:
        return rle_intervals([{"0":0, "1":1, "2":-1}[v] for v in label], 0.03, duration, 0.06), src
    except ValueError:
        return [], "annotation_duration_mismatch"

def find_directory(parent: Path, target: str) -> Path:
    matches = [p for p in parent.iterdir() if p.is_dir() and norm(p.name) == norm(target)]
    if len(matches) != 1:
        raise ValueError(f"Expected one {target} folder under {parent}, found {len(matches)}")
    return matches[0]

def split_hq(records: list[AudioRecord], seed: int = SEED) -> None:
    # Assign entire speakers per language, preserving original and manipulation/noisy variants.
    by_lang = defaultdict(set)
    for row in records:
        if row.speaker_id is None: raise ValueError("HQ-MPSD missing speaker ID")
        by_lang[row.language].add(row.speaker_id)
    assignments = {}
    for lang, speakers in sorted(by_lang.items()):
        ids = sorted(speakers)
        if len(ids) < 3:
            raise ValueError(f"{lang} has fewer than three distinct speakers")
        random.Random(seed).shuffle(ids)
        nval = max(1, round(len(ids)*0.10))
        ntest = max(1, round(len(ids)*0.10))
        # The same leading MLS ID is kept together even if found in two languages.
        fresh = [speaker for speaker in ids if speaker not in assignments]
        present = Counter(assignments[s] for s in ids if s in assignments)
        targets = {"validation": nval, "internal_test": ntest, "train": len(ids)-nval-ntest}
        for speaker in fresh:
            choice = max(targets, key=lambda k: targets[k]-present[k])
            assignments[speaker] = choice
            present[choice] += 1
        if any(present[k] == 0 for k in targets):
            raise ValueError(f"{lang}: shared speaker groups prevented a nonempty split")
    for row in records:
        row.split = assignments[row.speaker_id]
    for key in ("speaker_id","source_id"):
        groups = defaultdict(set)
        for r in records: groups[getattr(r,key)].add(r.split)
        if any(len(s)>1 for s in groups.values()):
            raise AssertionError(f"{key} leakage detected")

def build_hq(root: Path, hq: Path, report: dict) -> list[AudioRecord]:
    result = []
    unknown = Counter()
    failures = Counter()
    detail = defaultdict(Counter)
    variants = defaultdict(Counter)
    duration_deltas = defaultdict(list)
    duration_examples = defaultdict(list)
    partial_with_label = defaultdict(set)
    for lang in LANGS:
        zp = next((p for p in hq.glob("*.zip") if p.stem.casefold()==lang.casefold()), None)
        if zp is None:
            raise ValueError(f"{lang}.zip missing in {hq}")
        print(f"Reading {lang}.zip headers and annotations...", flush=True)
        with zipfile.ZipFile(zp) as z:
            labels = read_hq_labels(z)
            detail[lang]["native_annotation_rows"] = len(labels)
            for entry in z.infolist():
                name = entry.filename
                if not name.lower().endswith(".flac"):
                    continue
                cat = category(name)
                if cat is None:
                    unknown["/".join(PurePosixPath(name).parts[:-1])] += 1
                    continue
                try:
                    src, speaker = source_speaker(name, lang)
                    with z.open(entry) as f:
                        rate, dur = flac_header(f.read(42))
                except (ValueError, OSError, RuntimeError, zipfile.BadZipFile):
                    failures[lang + "/unreadable_or_invalid_id"] += 1
                    continue
                intervals, annotation = hq_intervals(name, cat, labels, dur)
                if cat == "partial_fake":
                    key = lang + "/" + variant(name)
                    variants[key][annotation] += 1
                    variants[key]["total"] += 1
                    if intervals: variants[key]["frame_labels_available"] += 1
                    native_label, _ = hq_label_match(name, labels)
                    if native_label is not None:
                        delta = len(native_label)*0.03-dur
                        duration_deltas[key].append(delta)
                        if annotation=="annotation_duration_mismatch" and len(duration_examples[key])<5:
                            duration_examples[key].append({
                                "file": name, "label_frames": len(native_label),
                                "audio_seconds": round(dur,6),
                                "annotation_seconds_30ms": round(len(native_label)*0.03,6),
                                "annotation_minus_audio_s": round(delta,6),
                                "implied_hop_ms": round(1000*dur/len(native_label),4)
                            })
                        if intervals: partial_with_label[key].add(src)
                detail[lang][cat] += 1
                detail[lang][annotation] += 1
                result.append(AudioRecord("HQ-MPSD", f"{lang}:{name}", lang, speaker, src, "",
                    cat, None, rel(zp,root), name, rate, round(dur,7), int(cat!="bonafide"),
                    intervals, annotation))
    report["hq_languages"] = {k: dict(v) for k,v in detail.items()}
    report["hq_partial_variants"] = {k:dict(v, distinct_annotated_sources=len(partial_with_label[k])) for k,v in sorted(variants.items())}
    report["hq_duration_diagnostics"] = {
        k: {"matched_count":len(ds), "median_difference_seconds":round(statistics.median(ds),6),
            "min_difference_seconds":round(min(ds),6), "max_difference_seconds":round(max(ds),6),
            "mismatch_examples":duration_examples[k]}
        for k,ds in sorted(duration_deltas.items()) if ds
    }
    report["hq_unknown_folders"] = dict(unknown)
    report["hq_invalid_audio"] = dict(failures)
    if not result: raise ValueError("No recognized HQ-MPSD audio")
    split_hq(result)
    return result

def read_ps_protocols(database: Path, label_keys: set[str]):
    """Find exact utterance matches in evaluation protocols with real/spoof text labels."""
    result = {}
    conflicts = set()
    matches = {}
    prot_root = database/"protocols"
    if not prot_root.is_dir():
        return result, {}
    for p in sorted(prot_root.rglob("*.txt")):
        if "eval" not in p.name.lower():
            continue
        if "asv." in p.name.lower() or ".asv." in p.name.lower():
            continue
        count = 0
        for line in p.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            fields = line.split()
            if not fields: continue
            classes = {"bonafide":0, "bona-fide":0, "spoof":1}
            if fields[-1].lower() not in classes:
                continue
            ids = [PurePosixPath(f).stem for f in fields if PurePosixPath(f).stem in label_keys]
            if len(ids) != 1: continue
            key, lab = ids[0], classes[fields[-1].lower()]
            if key in result and result[key] != lab:
                conflicts.add(key)
            result[key] = lab
            count += 1
        if count: matches[str(p.relative_to(database))] = count
    for key in conflicts: result.pop(key,None)
    return result, matches

def load_ps_labels(ps: Path, report: dict):
    """Only deserialize the exact official v1.2 archive after MD5 verification.
    Stream the large NPY member to a temporary on-disk file, rather than buffering it
    as another oversized byte string in memory. The file is removed on exit.
    """
    import numpy as np
    path = ps/"database_segment_labels_v1.2.tar.gz"
    if not path.is_file():
        raise ValueError("Official labels archive missing. Object arrays may contain pickle, so extracted unknown objects are not loaded.")
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): digest.update(chunk)
    if digest.hexdigest() != LABEL_ARCHIVE_MD5:
        raise ValueError("PartialSpoof labels archive checksum does not match official Zenodo v1.2")
    report["ps_label_archive_checksum_verified"]=True
    print("Streaming official 20 ms label member to temporary disk storage...",flush=True)
    with tempfile.TemporaryDirectory(prefix="ps_labels_",dir=ps) as temp:
        npy = Path(temp)/"eval_seglab_0.02.npy"
        found = False
        with tarfile.open(path,"r|gz") as t:
            for m in t:
                if not(m.isfile() and PurePosixPath(m.name).name=="eval_seglab_0.02.npy"):
                    continue
                found = True
                report["ps_label_member_bytes"]=m.size
                report["ps_label_member_mib"]=round(m.size/(1024**2),2)
                if not 0<m.size<=3*1024**3:
                    raise ValueError(f"Official evaluation label member is {m.size:,} bytes, beyond the 3 GiB safeguard")
                if shutil.disk_usage(ps).free < m.size + 2*1024**3:
                    raise ValueError("Insufficient disk space for temporary label file")
                f=t.extractfile(m)
                if f is None: raise ValueError("Could not read evaluation labels")
                with f,npy.open("wb") as out:
                    shutil.copyfileobj(f,out,length=1024*1024)
                if npy.stat().st_size!=m.size: raise ValueError("Incomplete label extraction")
                break
        if not found: raise ValueError("Could not locate official 20 ms eval labels")
        print("Reading verified label dictionary (this may take a few minutes)...",flush=True)
        raw=np.load(npy,allow_pickle=True).item()
    if not isinstance(raw,dict): raise ValueError("Unexpected label object; expected utterance-to-array dictionary")
    report["ps_raw_label_entries"]=len(raw)
    report["ps_raw_example_ids"]=[str(k) for k in list(raw)[:5]]
    out={}
    value_counts=Counter()
    odd=[]
    for key,value in raw.items():
        if isinstance(key,bytes): key=key.decode("utf-8")
        k=PurePosixPath(str(key)).stem
        arr=np.asarray(value).reshape(-1)
        vals,counts=np.unique(arr,return_counts=True)
        for v,n in zip(vals,counts): value_counts[str(v)]+=int(n)
        if len(arr)==0 or not np.isin(arr,[0,1]).all():
            if len(odd)<5: odd.append({"id":k,"length":len(arr),"values":list(map(str,vals[:15]))})
            continue
        if k in out: raise ValueError(f"Duplicate PartialSpoof label key: {k}")
        out[k]=arr.astype("uint8")
    report["ps_native_value_counts"]=dict(value_counts)
    if len(out)!=len(raw):
        report["ps_nonbinary_or_empty_label_examples"]=odd
        raise ValueError(f"Unexpected non-binary or empty arrays: {len(raw)-len(out):,}; review native values")
    return out

def infer_ps_mapping(labels: dict, protocol: dict) -> int:
    """Infer bona fide native value only from exact official protocol matches.
    Fail closed if mapping is not consistent. No external predictions are used.
    """
    bona = Counter()
    for k,y in protocol.items():
        if y == 0:
            vals=set(labels[k].tolist())
            if len(vals)!=1: raise ValueError("Bona fide protocol matched a mixed segment label")
            bona[next(iter(vals))]+=1
    if len(bona)!=1 or sum(bona.values())<10:
        raise ValueError(f"Insufficient consistent bona fide protocol evidence: {dict(bona)}")
    real = next(iter(bona))
    spoof = [k for k,y in protocol.items() if y==1]
    if len(spoof)<10 or any(not (labels[k] != real).any() for k in spoof):
        raise ValueError("Spoof protocol and segment label polarity do not agree")
    return real

def build_ps(root: Path, ps: Path, report: dict) -> list[AudioRecord]:
    db=ps/"database"
    if not db.is_dir(): raise ValueError("PartialSpoof/database not found")
    print("Reading verified PartialSpoof evaluation labels...",flush=True)
    labels=load_ps_labels(ps, report)
    report["ps_label_count"]=len(labels)
    report["ps_label_example_ids"]=list(sorted(labels))[:10]
    protocol, matched = read_ps_protocols(db,set(labels))
    report["ps_protocol_files"]=matched
    report["ps_protocol_counts"]=dict(Counter(protocol.values()))
    examples=[]
    if not matched:
        for f in sorted((db/"protocols").rglob("*.txt")):
            if "eval" in f.name.lower() and len(examples)<6:
                with f.open(encoding="utf-8-sig",errors="replace") as h:
                    examples.append({"file":f.relative_to(db).as_posix(),"first_line":h.readline().strip()[:300]})
    if examples: report["ps_eval_protocol_examples"]=examples
    real=infer_ps_mapping(labels,protocol)
    report["ps_native_bonafide_value"]=real
    paths=defaultdict(list)
    for p in (db/"eval").rglob("*.wav"):
        paths[p.stem].append(p)
    report["ps_eval_audio_count"]=sum(map(len,paths.values()))
    report["ps_unmatched_audio_examples"]=[k for k in sorted(paths) if k not in labels][:10]
    report["ps_unmatched_label_examples"]=[k for k in sorted(labels) if k not in paths][:10]
    report["ps_missing_audio"]=len(set(labels)-set(paths))
    report["ps_unlabelled_audio"]=len(set(paths)-set(labels))
    report["ps_duplicate_matched_ids"]=sum(len(paths[k])>1 for k in set(labels)&set(paths))
    result=[]
    bad=Counter()
    bad_examples=[]
    for k in sorted(labels):
        if len(paths.get(k,[])) != 1: continue
        p=paths[k][0]
        try:
            rate,dur=wav_header(p)
            arr=(labels[k]!=real).astype("uint8")
            intervals=rle_intervals(arr,0.02,dur,0.045)
        except (OSError,ValueError,wave.Error,EOFError) as e:
            bad["bad_header_or_duration_mismatch"]+=1
            if len(bad_examples)<10:
                bad_examples.append({"id":k,"error":str(e)})
            continue
        result.append(AudioRecord("PartialSpoof",k,"English",None,k,"external_test",
            "manipulated" if arr.any() else "bonafide",rel(p,root),None,None,
            rate,round(dur,7),int(arr.any()),intervals,"ps_verified_frame20ms"))
    report["ps_skipped"]=dict(bad)
    report["ps_duration_mismatch_examples"]=bad_examples
    report["ps_complete"]=len(result)==len(labels) and not report["ps_unlabelled_audio"]
    if not result: raise ValueError("No correctly matched evaluation audio and labels")
    return result

def summarize(records: list[AudioRecord]) -> list[dict]:
    rows=defaultdict(Counter)
    for r in records:
        c=rows[(r.dataset,r.language,r.split)]
        c["utterances"]+=1
        c["manipulated"]+=r.utterance_label
        c["with_frame_annotation"]+=bool(r.intervals)
        c["without_frame_annotation"]+=not bool(r.intervals)
        if r.category=="partial_fake":
            c["partial_fake_utterances"]+=1
            c["partial_with_frame_annotation"]+=bool(r.intervals)
        c["audio_seconds"]+=r.duration_s
    return [dict(dataset=k[0],language=k[1],split=k[2],**{n:round(v,2) for n,v in c.items()}) for k,c in sorted(rows.items())]

def write_jsonl(path: Path, rows: list[AudioRecord]):
    temp=path.with_suffix(path.suffix+".tmp")
    with temp.open("w",encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(asdict(r),ensure_ascii=False,separators=(",",":"))+"\n")
    temp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(r"C:\4-2-SEMPROJECT"))
    args=p.parse_args()
    root=args.root.resolve()
    data=find_directory(root,"Datasets")
    manifest=data/"manifests_phase2_v2"
    manifest.mkdir(exist_ok=True)
    reports=root/"reports"
    reports.mkdir(exist_ok=True)
    report={"status":"IN_PROGRESS","version":"phase2_v2","seed":SEED,
            "hq_label_mapping_provisional":{"0":"bonafide","1":"fake","2":"ignored_transition"},
            "hq_frame_ms":30,"ps_frame_ms":20}
    try:
        hq=build_hq(root,find_directory(data,"HQ-MPSD"),report)
        for split in ("train","validation","internal_test"):
            write_jsonl(manifest/f"{split}.jsonl",[r for r in hq if r.split==split])
        report["hq_summary"]=summarize(hq)
        report["hq_status"]="review_required" if report["hq_unknown_folders"] or report["hq_invalid_audio"] else "manifest_built_review_mapping"
    except Exception as e:
        report["hq_error"]=str(e)
    try:
        ps=build_ps(root,find_directory(data,"PartialSpoof"),report)
        report["ps_summary"]=summarize(ps)
        if report["ps_complete"]:
            write_jsonl(manifest/"external_test.jsonl",ps)
            report["ps_status"]="complete"
        else:
            write_jsonl(manifest/"external_test_INCOMPLETE.jsonl",ps)
            report["ps_status"]="incomplete_review_required"
    except Exception as e:
        report["ps_error"]=str(e)
    report["status"]="REVIEW_REQUIRED"
    report_path=reports/"preprocessing_report_v2.json"
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("\nPreprocessing inspection finished. Review report before training:",report_path)
    print(json.dumps(report,indent=2)[:14000])

if __name__ == "__main__":
    main()
