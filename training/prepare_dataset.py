#!/usr/bin/env python3
"""Prepare small, speaker-disjoint Tamil speech/non-speech JSONL datasets."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from math import pi, sin, sqrt
from pathlib import Path, PurePosixPath
import random
import shutil
import struct
import subprocess
import tarfile

REV = "0bc9df68e92fd6bb54176bf7eb29e2b9e97cb218"
BASE_URL = "https://huggingface.co/datasets/MLCommons/ml_spoken_words/resolve/" + REV + "/data/"
ARCHIVES = {
    "train": ("opus/ta/train/audio/0.tar.gz", "c5d11d782631f656fba28ba755854ec5e7bfccbd94c46500e3c2ffede2ea984a"),
    "dev": ("opus/ta/dev/audio/0.tar.gz", "4b900e7261dd7c784f4573231a477d8cebd4add3bba95865df927b380bc16a64"),
    "test": ("opus/ta/test/audio/0.tar.gz", "e75fb823f80e531be3d8e0ea878afcc2a577dd91dc15721b98b88bbbaff91c79"),
    "splits": ("splits/ta/splits.tar.gz", "e654beeeb037413e599ad81b11db244f4734447b43c8f9d4a089ec14bb655402"),
}
SPLITS = {"train": "train", "dev": "validation", "test": "test"}
RATE = 16_000
FAMILIES = ("wideband", "filtered-noise", "tone", "music-like", "chirp", "pulses")
SEED = 137
ESC_REV = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
ESC_BASE = "https://raw.githubusercontent.com/karolpiczak/ESC-50/" + ESC_REV + "/"
ESC_META_SHA = "ca660da60191a97de289983a05821c9382d852a38a2ba8428980816b68cf6246"
ESC_LIMITS = {"train": 30, "dev": 10, "test": 10}
ESC_FOLDS = {"train": {"1", "2", "3"}, "dev": {"4"}, "test": {"5"}}


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(cache, key, offline):
    filename, expected = ARCHIVES[key]
    path = cache / f"ta-{key}.tar.gz"
    if path.is_file() and sha(path) == expected:
        return path
    if offline:
        raise RuntimeError(f"Missing or corrupt pinned archive: {path}")
    temporary = path.with_suffix(".partial")
    try:
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                        "--retry", "2", "--max-time", "90", "--output", str(temporary),
                        BASE_URL + filename + "?download=true"], check=True)
        if sha(temporary) != expected:
            raise RuntimeError(f"Checksum mismatch: {filename}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def metadata(path):
    splits = {}
    with tarfile.open(path, "r:gz") as archive:
        for part in SPLITS:
            members = [m for m in archive.getmembers() if m.isfile()
                       and PurePosixPath(m.name).name == part + ".csv"]
            if len(members) != 1:
                raise RuntimeError(f"Expected one {part}.csv in pinned split archive.")
            table = csv.DictReader(io.TextIOWrapper(archive.extractfile(members[0]), encoding="utf-8-sig"))
            splits[part] = {r["LINK"].replace("/", "_"): r["SPEAKER"]
                            for r in table if r["VALID"].lower() == "true" and r["SPEAKER"]}
    return splits


def choose_speakers(metadata_by_split, limits):
    """Assign each source speaker to at most one of their official partitions."""
    all_speakers = sorted(set().union(*(set(d.values()) for d in metadata_by_split.values())))
    original = {part: set(rows.values()) for part, rows in metadata_by_split.items()}
    for trial in range(1000):
        assignment = {}
        for speaker in all_speakers:
            available = [part for part in SPLITS if speaker in original[part]]
            weights = [{"train": 2, "dev": 1, "test": 1}[part] for part in available]
            seed = int(digest(f"{SEED}:{trial}:{speaker}")[:16], 16)
            assignment[speaker] = random.Random(seed).choices(available, weights)[0]
        eligible = {
            part: {clip: speaker for clip, speaker in rows.items() if assignment[speaker] == part}
            for part, rows in metadata_by_split.items()
        }
        if all(len(eligible[part]) >= limits[part] and len(set(eligible[part].values())) >= 5
               for part in SPLITS):
            return trial, eligible
    raise RuntimeError("Requested caps could not fit a disjoint split; reduce requested positives.")


def choose_clips(eligible, limit):
    buckets = {}
    for clip, speaker in eligible.items():
        buckets.setdefault(speaker, []).append(clip)
    ordered = sorted(buckets, key=lambda s: digest(f"{SEED}:speaker:{s}"))
    for clips in buckets.values():
        clips.sort(key=lambda c: digest(f"{SEED}:clip:{c}"), reverse=True)
    chosen = {}
    while len(chosen) < limit:
        for speaker in ordered:
            if buckets[speaker]:
                chosen[buckets[speaker].pop()] = speaker
                if len(chosen) == limit:
                    return chosen
    return chosen


def decode(opus):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "1",
                          "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", str(RATE), "pipe:1"],
                         input=opus, stdout=subprocess.PIPE, check=True).stdout
    n = len(raw) // 2
    if n == 0:
        raise RuntimeError("Decoded empty Tamil speech clip.")
    samples = struct.unpack(f"<{n}h", raw)
    if n > RATE:
        start = (n - RATE) // 2
        samples = samples[start:start + RATE]
    return samples


def pcm(samples):
    extra = RATE - len(samples)
    return b"\0\0" * (extra // 2) + struct.pack(f"<{len(samples)}h", *samples) + b"\0\0" * (extra - extra // 2)


def mock_non_speech(length, rms, part, clip_id, family):
    seed = int(digest(f"{SEED}:non-speech:{part}:{clip_id}:{family}")[:16], 16)
    rng = random.Random(seed)
    f = rng.uniform(80, 1800)
    vibrato = rng.uniform(0.5, 6)
    phases = [rng.uniform(0, 2 * pi) for _ in range(4)]
    initial = rng.uniform(0.0, 0.3)
    data = []
    previous = 0.0
    for i in range(length):
        t = i / RATE
        noise = rng.uniform(-1, 1)
        if family == "wideband":
            val = noise
        elif family == "filtered-noise":
            previous = 0.93 * previous + 0.07 * noise
            val = previous
        elif family == "tone":
            val = sin(2 * pi * f * t + phases[0])
        elif family == "music-like":
            val = sum(sin(2 * pi * f * ratio * t + phase) / (1 + j)
                      for j, (ratio, phase) in enumerate(zip((1, 1.25, 1.5, 2), phases)))
        elif family == "chirp":
            val = sin(2 * pi * (f * t + 1200 * t*t) + phases[0])
        else:
            val = noise * (0.13 + (1.0 if (t * vibrato + initial) % 1 < 0.15 else 0))
        data.append(min(1, i / 80, (length - i) / 80) * val)
    raw_rms = sqrt(sum(x*x for x in data) / length)
    factor = max(1, rms) / max(0.0001, raw_rms)
    return [min(32767, max(-32768, round(x * factor))) for x in data]


def record(sound, label, source, clip_id):
    return {"pcm": base64.b64encode(pcm(sound)).decode("ascii"), "label": label,
            "source": source, "id": clip_id}


def esc_get(cache, relative, offline, expected=None):
    path = cache / Path(relative).name
    if path.is_file() and (sha(path) == expected if expected else path.stat().st_size > 44):
        return path
    if offline:
        raise RuntimeError(f"Missing or corrupt ESC-10 cache file: {path}")
    temporary = path.with_suffix(".partial")
    try:
        # Files come from an immutable Git revision; CSV additionally has a pinned digest.
        for base in [ESC_BASE, f"https://cdn.jsdelivr.net/gh/karolpiczak/ESC-50@{ESC_REV}/"]:
            response = subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                                       "--retry", "1", "--connect-timeout", "15", "--max-time", "30",
                                       "--output", str(temporary), base + relative], check=False)
            if response.returncode == 0:
                break
        else:
            raise RuntimeError(f"Download failed: ESC-10 {relative}")
        if expected and sha(temporary) != expected:
            raise RuntimeError(f"Checksum mismatch: ESC-10 {relative}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def esc_load(cache, offline, workers):
    cache.mkdir(parents=True, exist_ok=True)
    with esc_get(cache, "meta/esc50.csv", offline, ESC_META_SHA).open(newline="") as f:
        available = [row for row in csv.DictReader(f) if row["esc10"] == "True"
                     and row["category"] != "crying_baby"]
    selected = {}
    for part, folds in ESC_FOLDS.items():
        by_category = {}
        for row in available:
            if row["fold"] in folds:
                by_category.setdefault(row["category"], []).append(row)
        for category, rows in by_category.items():
            rows.sort(key=lambda row: digest(f"{SEED}:ESC-10:{row['filename']}"))
        candidates = []
        used_sources = set()
        for i in range(max(map(len, by_category.values()))):
            for category in sorted(by_category):
                if i < len(by_category[category]):
                    row = by_category[category][i]
                    if row["src_file"] not in used_sources:
                        candidates.append(row)
                        used_sources.add(row["src_file"])
        selected[part] = candidates[:ESC_LIMITS[part]]
        if len(selected[part]) != ESC_LIMITS[part]:
            raise RuntimeError(f"Not enough qualifying ESC-10 clips: {part}")
    all_rows = [row for rows in selected.values() for row in rows]
    if len({row["src_file"] for row in all_rows}) != len(all_rows):
        raise RuntimeError("ESC-10 source-recording overlap.")
    def fetch(row):
        return esc_get(cache, "audio/" + row["filename"], offline)
    with ThreadPoolExecutor(max_workers=min(12, max(4, workers * 2))) as pool:
        paths = list(pool.map(fetch, all_rows))
    files = dict(zip((row["filename"] for row in all_rows), paths))
    return {part: [(row, files[row["filename"]]) for row in rows] for part, rows in selected.items()}


def esc_samples(path, length, target_rms):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "1",
                          "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(RATE), "pipe:1"],
                         stdout=subprocess.PIPE, check=True).stdout
    full = struct.unpack(f"<{len(raw) // 2}h", raw)
    starts = range(0, max(1, len(full) - length + 1), 1600)
    start = max(starts, key=lambda j: sum(x*x for x in full[j:j + length:4]))
    sound = full[start:start + length]
    src_rms = sqrt(sum(x*x for x in sound) / len(sound))
    factor = target_rms / max(1, src_rms)
    return [min(32767, max(-32768, round(x * factor))) for x in sound]


def make_split(part, path, chosen, out, workers, esc):
    archives = {}
    with tarfile.open(path, "r:gz") as f:
        for member in f:
            name = PurePosixPath(member.name).name
            if member.isfile() and name in chosen:
                archives[name] = f.extractfile(member).read()
    if set(archives) != set(chosen):
        raise RuntimeError(f"Official CSV and audio archive mismatch for {part}")
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (clip, samples) in enumerate(zip(chosen, pool.map(decode, (archives[c] for c in chosen)))):
            clip_id = digest("MSWC:ta:" + clip)[:20]
            rows.append(record(samples, 1, "mlcommons-mswc-ta", f"ta-{clip_id}"))
            rms = sqrt(sum(x*x for x in samples) / len(samples))
            if i < len(esc):
                row, path = esc[i]
                noise = esc_samples(path, len(samples), rms)
                rows.append(record(noise, 0, "esc10-" + row["category"], row["filename"]))
            else:
                family = FAMILIES[i % len(FAMILIES)]
                noise = mock_non_speech(len(samples), rms, part, clip_id, family)
                rows.append(record(noise, 0, f"synthetic-{family}", f"non-speech-{part}-{clip_id}"))
    random.Random(int(digest(f"{SEED}:order:{part}")[:16], 16)).shuffle(rows)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    return {"examples": len(rows), "speech": len(chosen), "non_speech": len(chosen),
            "speakers": len(set(chosen.values())), "esc10": min(len(chosen), len(esc)), "sha256": sha(out)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--out", dest="out", type=Path, default=Path("training/data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("training/cache"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--esc10", action="store_true", help="Include fold-separated CC BY environmental negatives.")
    parser.add_argument("--train-positives", type=int, default=240)
    parser.add_argument("--validation-positives", type=int, default=80)
    parser.add_argument("--test-positives", type=int, default=80)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    limits = {"train": args.train_positives, "dev": args.validation_positives, "test": args.test_positives}
    if min(limits.values()) < 5 or not 1 <= args.workers <= 16:
        parser.error("Use at least five positives per split and 1–16 workers.")
    if not shutil.which("ffmpeg") or (not args.offline and not shutil.which("curl")):
        parser.error("FFmpeg is required; curl is also required to download.")
    args.out.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    raw = {key: download(args.cache_dir, key, args.offline) for key in ARCHIVES}
    esc = esc_load(args.cache_dir / "esc10", args.offline, args.workers) if args.esc10 else {}
    source_rows = metadata(raw["splits"])
    trial, eligible = choose_speakers(source_rows, limits)
    selected = {part: choose_clips(rows, limits[part]) for part, rows in eligible.items()}
    groups = [set(rows.values()) for rows in selected.values()]
    if sum(map(len, groups)) != len(set.union(*groups)):
        raise RuntimeError("Speaker leakage between selected splits.")
    manifest = {"dataset": "MLCommons/ml_spoken_words", "language": "ta", "license": "CC-BY-4.0",
                "revision": REV, "seed": SEED, "speaker_assignment_trial": trial,
                "speaker_disjoint": True, "negative_source": "synthetic+esc10" if esc else "synthetic-only",
                "sample_rate": RATE, "samples_per_clip": RATE, "splits": {}}
    if esc:
        manifest["esc10_revision"] = ESC_REV
    for part, output in SPLITS.items():
        manifest["splits"][output] = make_split(
            part, raw[part], selected[part], args.out / f"{output}.jsonl", args.workers, esc.get(part, []))
    payload = json.dumps(manifest, indent=2) + "\n"
    (args.out / "dataset_manifest.json").write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
