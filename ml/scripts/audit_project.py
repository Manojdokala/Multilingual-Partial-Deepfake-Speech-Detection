"""Phase 1: local, read-only dataset inspection. No third-party packages required."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys
import wave
import zipfile

ROOT = Path(r"C:\4-2-SEMPROJECT")
AUDIO = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus", ".sph", ".aiff"}
TEXT = {".csv", ".tsv", ".txt", ".json", ".jsonl", ".lab", ".rttm", ".seg", ".ctm", ".yaml", ".yml", ".textgrid", ".lst"}
BINARY = {".npy", ".npz", ".pkl", ".pickle", ".pt", ".mat", ".h5", ".hdf5", ".parquet"}
LANGUAGES = ("English", "German", "Spanish", "Dutch", "French", "Italian", "Polish", "Portuguese")
FOLDERS = ("Datasets", "configs", "scripts", "preprocessing", "models", "training",
           "evaluation", "checkpoints", "reports", "results/metrics", "results/graphs",
           "results/predictions", "application", "tests", "docs")
MAX_PREVIEW = 2000

def kind(name: str) -> str:
    n = name.lower()
    if n.endswith(".tar.gz"): return ".tar.gz"
    if n.endswith(".tar.bz2"): return ".tar.bz2"
    if n.endswith(".tar.xz"): return ".tar.xz"
    if n.startswith("readme") or Path(n).name.startswith("readme"): return "README"
    return Path(n).suffix or "(no extension)"

def relative(p: Path, base: Path) -> str:
    return p.relative_to(base).as_posix()

def priority(name: str) -> int:
    n = name.lower()
    if "readme" in n: return 0
    if re.search(r"annotat|protocol|segment|label|timestamp|metadata|manifest|split|vad|trial|trial_list|ground.?truth", n): return 1
    return 2

def text_preview(data: bytes) -> str:
    # A bounded metadata preview. No audio is ever opened as text.
    enc = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    s = data.decode(enc, errors="replace")
    if "\x00" in s: return "[binary/non-text content]"
    return "\n".join(line[:600] for line in s.splitlines()[:8])[:MAX_PREVIEW]

def binary_preview(data: bytes, ext: str) -> str:
    if ext == ".npy" and data.startswith(b"\x93NUMPY") and len(data) >= 10:
        major = data[6]
        if major == 1:
            size = struct.unpack_from("<H", data, 8)[0]
            start = 10
        elif major in (2, 3) and len(data) >= 12:
            size = struct.unpack_from("<I", data, 8)[0]
            start = 12
        else:
            return "NPY: unknown format version; not decoded"
        return "NPY header: " + data[start:start+min(size, 1200)].decode("latin1", errors="replace").strip()
    return "Binary metadata present; not deserialized."

def audio_info(path: Path) -> str:
    try:
        if path.suffix.lower() == ".wav":
            with wave.open(str(path), "rb") as f:
                return f"{f.getframerate()} Hz, {f.getnchannels()} ch, {f.getnframes()/f.getframerate():.3f}s"
        if path.suffix.lower() == ".flac":
            with path.open("rb") as f:
                hdr = f.read(42)
            if hdr.startswith(b"fLaC") and len(hdr) >= 42 and hdr[4] & 127 == 0:
                bits = int.from_bytes(hdr[18:26], "big")
                rate = bits >> 44
                channels = ((bits >> 41) & 7) + 1
                samples = bits & ((1 << 36) - 1)
                if rate:
                    return f"{rate} Hz, {channels} ch, {samples/rate:.3f}s"
    except (OSError, EOFError, wave.Error):
        return "metadata not readable with standard library"
    return "metadata decoding deferred"

def group_for(rel: str) -> str:
    parts = rel.split("/")
    top = parts[0] if len(parts) > 1 else "(dataset root)"
    lower = "/".join(parts[:-1]).lower()
    lang = next((lang for lang in LANGUAGES if re.search(r"(?<![a-z])"+lang.lower()+r"(?![a-z])", lower)), "")
    return f"{top}/{lang}" if lang and top.lower() != lang.lower() else top

def inspect_zip(path: Path, base: Path, lines: list[str]) -> None:
    lines.append(f"\nZIP ARCHIVE: {relative(path, base)} ({path.stat().st_size/1e9:.3f} GB)")
    try:
        with zipfile.ZipFile(path) as z:
            infos = [i for i in z.infolist() if not i.is_dir()]
            counts = Counter(kind(i.filename) for i in infos)
            lines.append(f"  Files: {len(infos):,}; nominal extracted size: {sum(i.file_size for i in infos)/1e9:.3f} GB")
            lines.append("  Extensions: " + str(dict(counts.most_common(18))))
            groups = Counter("/".join(i.filename.replace("\\", "/").split("/")[:3]) for i in infos if kind(i.filename) in AUDIO)
            lines.append("  Audio path groups: " + str(dict(groups.most_common(12))))
            audios = [i.filename for i in infos if kind(i.filename) in AUDIO]
            for n in audios[:4]: lines.append(f"  Audio example: {n}")
            metadata = sorted((i for i in infos if kind(i.filename) in TEXT | BINARY | {"README"}), key=lambda i:(priority(i.filename), i.filename))
            seen = Counter()
            for item in metadata:
                ext = kind(item.filename)
                cat = (ext, priority(item.filename))
                if seen[cat] >= 2 or sum(seen.values()) >= 10: continue
                seen[cat] += 1
                lines.append(f"  Metadata entry: {item.filename} ({item.file_size:,} bytes)")
                try:
                    with z.open(item) as f: raw = f.read(4096)
                    summary = text_preview(raw) if ext in TEXT | {"README"} else binary_preview(raw, ext)
                    lines.append("    " + summary.replace("\n", "\n    "))
                except (OSError, RuntimeError, zipfile.BadZipFile, NotImplementedError) as e:
                    lines.append(f"    Preview unavailable: {type(e).__name__}")
            if not metadata: lines.append("  No recognized metadata files in archive.")
    except (OSError, zipfile.BadZipFile, RuntimeError) as e:
        lines.append(f"  Archive inspection failed: {type(e).__name__}")

def scan_dataset(base: Path, lines: list[str]) -> None:
    counts = defaultdict(Counter)
    sizes = Counter()
    audio_groups = Counter()
    audio_samples: dict[str, list[Path]] = defaultdict(list)
    labels: dict[str, list[Path]] = defaultdict(list)
    archives = []
    warnings = []
    if not base.exists():
        lines.append("Datasets directory not found.")
        return
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False, onerror=lambda e: warnings.append(str(e))):
        dirnames.sort()
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if p.is_symlink(): continue
            try:
                size = p.stat().st_size
            except OSError:
                warnings.append(f"Unreadable: {relative(p, base)}")
                continue
            rel = relative(p, base)
            ext = kind(name)
            g = group_for(rel)
            counts[g][ext] += 1
            sizes[g] += size
            if ext in AUDIO:
                key = "/".join(rel.split("/")[:min(3,len(rel.split("/"))-1)]) or "(root)"
                audio_groups[key] += 1
                if len(audio_samples[g]) < 4: audio_samples[g].append(p)
            elif ext in TEXT | BINARY | {"README"}:
                # Retain a bounded set of candidates per group and category.
                labels[g].append(p)
            elif ext in {".zip", ".tar.gz", ".tar.bz2", ".tar.xz", ".7z", ".rar"}:
                archives.append(p)
    lines.append("\nEXTRACTED DATASET INVENTORY (archive contents counted separately)")
    lines.append(f"Total extracted audio files: {sum(c[e] for c in counts.values() for e in AUDIO):,}")
    for g, c in sorted(counts.items()):
        lines.append(f"\n  {g} | {sum(c.values()):,} files | {sizes[g]/1e9:.3f} GB on disk")
        lines.append("  File types: " + str(dict(c.most_common(20))))
        for p in audio_samples[g]:
            lines.append(f"  Audio example: {relative(p, base)} | {audio_info(p)}")
        candidates = sorted(labels[g], key=lambda p: (priority(relative(p, base)), kind(p.name), str(p).lower()))
        seen = Counter()
        selected = 0
        for p in candidates:
            ext = kind(p.name)
            key = (ext, priority(relative(p, base)))
            if seen[key] >= 2 or selected >= 12: continue
            seen[key] += 1; selected += 1
            lines.append(f"  Metadata example: {relative(p, base)}")
            try:
                with p.open("rb") as f: raw = f.read(4096)
                summary = text_preview(raw) if ext in TEXT | {"README"} else binary_preview(raw, ext)
                lines.append("    " + summary.replace("\n", "\n    "))
            except OSError: lines.append("    Preview unavailable.")
    lines.append("\nLARGEST AUDIO PATH GROUPS:")
    for g, n in audio_groups.most_common(30): lines.append(f"  {g}: {n:,}")
    if archives:
        lines.append("\nARCHIVES")
        for p in sorted(archives):
            if p.suffix.lower() == ".zip":
                inspect_zip(p, base, lines)
            else:
                lines.append(f"  {relative(p, base)} | {p.stat().st_size/1e9:.3f} GB | not decompressed during audit")
    if warnings: lines.extend(["\nSCAN WARNINGS:"]+warnings[:10])
    if not counts: lines.append("No dataset files found. Check the folder path.")

def check_environment(root: Path, lines: list[str]) -> None:
    lines.extend(["ENVIRONMENT", f"OS: {platform.system()} {platform.release()} ({platform.machine()})",
                  f"Python: {sys.version.split()[0]}",
                  f"Free disk: {shutil.disk_usage(root).free/1e9:.2f} GB"])
    for p in ("torch","torchaudio","transformers","numpy","soundfile","librosa","scikit-learn","streamlit"):
        try: v = md.version(p)
        except md.PackageNotFoundError: v = "not installed"
        lines.append(f"{p}: {v}")
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            result = subprocess.run([smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                    capture_output=True, text=True, timeout=20, check=False)
            lines.append("NVIDIA GPU: " + (result.stdout.strip() or "query failed"))
        except (OSError, subprocess.TimeoutExpired): lines.append("NVIDIA GPU query unavailable")
    else: lines.append("nvidia-smi not found on PATH.")
    try: md.version("torch")
    except md.PackageNotFoundError: lines.append("PyTorch CUDA check deferred until installation."); return
    try:
        r = subprocess.run([sys.executable, "-c", "import torch; print('torch='+torch.__version__); print('CUDA available='+str(torch.cuda.is_available())); print('CUDA build='+str(torch.version.cuda))"],
                           text=True, capture_output=True, timeout=45, check=False)
        lines.append(r.stdout.strip() if r.returncode == 0 else "PyTorch import failed; environment setup required.")
    except (OSError, subprocess.TimeoutExpired): lines.append("PyTorch GPU check timed out.")

def bootstrap(root: Path) -> None:
    if not root.is_dir():
        raise SystemExit(f"Project root does not exist: {root}. Create it or supply --root.")
    for folder in FOLDERS:
        (root/folder).mkdir(parents=True, exist_ok=True)
    # Copy starter artifacts without touching existing files or the datasets.
    package = Path(__file__).resolve().parent.parent
    files = ["scripts/audit_project.py","configs/project.json","docs/manifest_contract.md","README_PHASE1.md","tests/test_audit.py"]
    for file in files:
        source = package/file
        destination = root/file
        if source.is_file() and not destination.exists():
            shutil.copy2(source, destination)

def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args=parser.parse_args()
    root=args.root.resolve()
    bootstrap(root)
    lines=["MULTILINGUAL PARTIAL DEEPFAKE SPEECH DETECTION — LOCAL DATA AUDIT",
           "Read-only on dataset files. This is a file inventory, not training or results.", ""]
    print("Checking Python and GPU...")
    check_environment(root, lines)
    # Prefer existing folder name; handle case-insensitive Windows and Linux test fixtures.
    matches=[p for p in root.iterdir() if p.is_dir() and p.name.casefold()=="datasets"]
    base=next((p for p in matches if any(p.iterdir())), root/"Datasets")
    print("Scanning dataset names and annotation formats (no audio uploaded)...")
    scan_dataset(base, lines)
    report=root/"reports"/"dataset_audit.txt"
    report.write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(f"\nAudit complete. Report: {report}")
    print("Send dataset_audit.txt to ChatGPT so the dataset adapters can be implemented correctly.")

if __name__ == "__main__":
    main()
