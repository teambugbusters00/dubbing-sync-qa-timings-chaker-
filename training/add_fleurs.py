#!/usr/bin/env python3
"""Create a combined Tamil + FLEURS Hindi/English data directory for train.cjs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import sqrt
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile

from eval_fleurs import ARCHIVE, CARD, REVISION, LimitedReader
from prepare_dataset import FAMILIES, RATE, decode, digest, mock_non_speech, record, sha

CONFIGS = ("hi_in", "en_us")
SPLITS = ("train", "test")
MAX_ENTRY = 4 * 1024 * 1024
MAX_PREFIX = 24 * 1024 * 1024


def collect(source, lang, split, limit, combined=False):
    found = []
    with tarfile.open(fileobj=LimitedReader(source), mode="r|gz") as archive:
        for item in archive:
            path = PurePosixPath(item.name)
            if (not item.isfile() or path.suffix.lower() != ".wav" or not 44 < item.size <= MAX_ENTRY
                    or (combined and split not in path.parts)):
                continue
            blob = archive.extractfile(item).read()
            try:
                samples = decode(blob)
            except (EOFError, ValueError, subprocess.SubprocessError):
                continue
            if len(samples) != RATE or sqrt(sum(x*x for x in samples)/RATE) < 30:
                continue
            fingerprint = sha256(blob).hexdigest()
            if not any(old["sha256"] == fingerprint for old in found):
                found.append({"member": path.name, "sha256": fingerprint, "samples": samples})
            if len(found) == limit:
                return found
    raise ValueError(f"Only {len(found)}/{limit} valid {lang} {split} clips in archive prefix")


def download_task(item, archive_dir, timeout):
    lang, split, limit = item
    path = archive_dir / f"{lang}.{split}.tar.gz" if archive_dir else None
    if path and path.is_file():
        with path.open("rb") as source:
            return item, collect(source, lang, split, limit)
    combined_path = archive_dir / f"{lang}.tar.gz" if archive_dir else None
    if combined_path and combined_path.is_file():
        with combined_path.open("rb") as source:
            return item, collect(source, lang, split, limit, combined=True)
    if archive_dir:
        raise FileNotFoundError(f"Missing {lang}.{split}.tar.gz or {lang}.tar.gz")
    urls = [
        (f"{ARCHIVE}/{lang}/audio/{split}.tar.gz", False),
        (f"https://storage.googleapis.com/xtreme_translations/FLEURS102/{lang}.tar.gz", True),
    ]
    reasons = []
    for url, combined in urls:
        try:
            prefix = min(MAX_PREFIX, max(4 * 1024 * 1024, limit * 350000))
            with subprocess.Popen(["curl", "--fail", "--silent", "--show-error", "--location",
                                   "--max-time", str(timeout), "--range", f"0-{prefix-1}", url],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as fetch:
                try:
                    return item, collect(fetch.stdout, lang, split, limit, combined)
                finally:
                    if fetch.poll() is None:
                        fetch.terminate()
        except (OSError, ValueError, EOFError, tarfile.TarError) as error:
            reasons.append(f"{type(error).__name__}: {error}")
    raise RuntimeError(f"{lang} {split}: " + " / ".join(reasons))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, required=True, help="Existing Tamil data/manifest directory.")
    ap.add_argument("--out", "--output-dir", type=Path, required=True, help="New, distinct combined directory.")
    ap.add_argument("--archive-dir", type=Path, help="Read local official archives without network.")
    ap.add_argument("--train-per-language", type=int, default=6)
    ap.add_argument("--test-per-language", type=int, default=5)
    ap.add_argument("--timeout", type=int, default=12)
    args = ap.parse_args()
    if not 1 <= args.train_per_language <= 50 or not 0 <= args.test_per_language <= 20:
        ap.error("Train per language must be 1–50, test 0–20.")
    if args.input_dir.resolve() == args.out.resolve() or args.out.exists():
        ap.error("Use a fresh output directory distinct from --input-dir.")
    if not shutil.which("ffmpeg"):
        ap.error("FFmpeg is required to decode the original WAV clips.")
    manifest = json.loads((args.input_dir / "dataset_manifest.json").read_text())
    if "fleurs" in manifest:
        ap.error("The input has already been augmented with FLEURS.")
    for split in ("train", "validation", "test"):
        if sha(args.input_dir / f"{split}.jsonl") != manifest["splits"][split]["sha256"]:
            ap.error(f"Input {split}.jsonl does not match the original manifest.")
    work = [(lang, split, n) for split, n in zip(SPLITS, (args.train_per_language, args.test_per_language))
            for lang in CONFIGS if n]
    with ThreadPoolExecutor(max_workers=4) as pool:
        groups = list(pool.map(lambda item: download_task(item, args.archive_dir, args.timeout), work))

    hashes = set()
    rows = {split: [] for split in SPLITS}
    provenance = {split: {} for split in SPLITS}
    for (lang, split, _), clips in groups:
        provenance[split][lang] = []
        for i, clip in enumerate(clips):
            if clip["sha256"] in hashes:
                raise RuntimeError("Duplicate FLEURS audio across requested clips; not writing mixed data.")
            hashes.add(clip["sha256"])
            key = digest(f"{lang}:{split}:{clip['member']}:{clip['sha256']}")[:20]
            ident = f"fleurs-{lang}-{split}-{key}"
            samples = clip["samples"]
            rms = sqrt(sum(x*x for x in samples)/len(samples))
            family = FAMILIES[i % len(FAMILIES)]
            negative = mock_non_speech(len(samples), rms, f"fleurs-{lang}-{split}", ident, family)
            rows[split].extend((record(samples, 1, f"fleurs-{lang}", ident),
                                record(negative, 0, f"synthetic-{family}", f"non-speech-{ident}")))
            provenance[split][lang].append({"member": clip["member"], "sha256": clip["sha256"]})

    staging = args.out.with_name(f".{args.out.name}.stage-{os.getpid()}")
    staging.mkdir(parents=True, exist_ok=False)
    try:
        for split in ("train", "validation", "test"):
            src = args.input_dir / f"{split}.jsonl"
            dst = staging / f"{split}.jsonl"
            shutil.copyfile(src, dst)
            added = rows.get(split, [])
            if added:
                with dst.open("a", encoding="utf-8") as target:
                    for row in added:
                        target.write(json.dumps(row, separators=(",", ":")) + "\n")
                details = manifest["splits"][split]
                details["original_tamil_speakers"] = details.pop("speakers", None)
                details["examples"] += len(added)
                details["speech"] += len(added)//2
                details["non_speech"] += len(added)//2
                details["fleurs_speech"] = len(added)//2
                details["sha256"] = sha(dst)
        manifest["language"] = "ta + hi_in + en_us"
        manifest["fleurs"] = {
            "dataset": "google/fleurs", "card": CARD, "revision": REVISION, "license": "CC-BY-4.0",
            "configs": list(CONFIGS), "train_per_language": args.train_per_language,
            "test_per_language": args.test_per_language, "provenance": provenance,
            "selection": "deterministic official split archive prefix, centered 1-second mono PCM",
            "positives": "separate-language read speech, not Hindi-English code-switching",
            "negatives": "deterministic RMS-matched synthetic negatives separately generated per split",
            "evaluation": "FLEURS test clips are never used for model fitting or validation",
        }
        text = json.dumps(manifest, indent=2) + "\n"
        (staging / "dataset_manifest.json").write_text(text)
        staging.rename(args.out)
        print(text, end="")
    finally:
        if staging.exists():
            shutil.rmtree(staging)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, tarfile.TarError) as error:
        print(f"FLEURS augmentation failed: {error}", file=sys.stderr)
        sys.exit(1)
