#!/usr/bin/env python3
"""Optional positive-only speech-presence check on a pinned official FLEURS test prefix."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
from urllib.request import Request, urlopen
import wave

REPO = "google/fleurs"
REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
ARCHIVE = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/data"
CARD = f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md"
CONFIGS = ("hi_in", "en_us", "ta_in", "te_in", "ml_in", "kn_in")
ROOT = Path(__file__).resolve().parents[1]
MAX_WIRE = 24 * 1024 * 1024
MAX_WAV = 4 * 1024 * 1024
CROP_MS = 2000

NODE_RUNNER = r"""
const fs = require("node:fs");
const path = require("node:path");
const [root, modelPath] = process.argv.slice(1);
const qa = require(path.join(root, "web", "timing.js"));
const vad = require(path.join(root, "web", "trained-vad.js"));
const model = vad.validateModel(JSON.parse(fs.readFileSync(modelPath, "utf8")));
const job = JSON.parse(fs.readFileSync(0, "utf8"));
for (const clip of job.clips) {
  const bytes = Buffer.from(clip.wav, "base64");
  const wav = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  const audio = qa.resample16k(qa.readWav(wav));
  const length = vad.SAMPLE_RATE * job.crop_ms / 1000;
  if (audio.length < length) throw Error("FLEURS excerpt is shorter than the requested crop.");
  const start = Math.floor((audio.length - length) / 2);
  const spans = vad.speechSpans(audio.subarray(start, start + length), model);
  delete clip.wav;
  clip.crop_start_ms = Math.round(start * 1000 / vad.SAMPLE_RATE);
  clip.speech_detected = spans.length > 0;
  clip.speech_spans_ms = spans;
}
console.log(JSON.stringify(job.clips));
"""


class LimitedReader:
    """Don't download the whole split if a server ignores Range."""

    def __init__(self, fileobj):
        self.fileobj = fileobj
        self.remaining = MAX_WIRE

    def read(self, size):
        if self.remaining <= 0:
            raise ValueError("Reached archive prefix byte limit")
        data = self.fileobj.read(min(size, self.remaining))
        self.remaining -= len(data)
        return data


def read_prefix(source, count, language):
    clips = []
    with tarfile.open(fileobj=LimitedReader(source), mode="r|gz") as archive:
        for ordinal, member in enumerate(archive):
            if not member.isfile() or not member.name.lower().endswith(".wav"):
                continue
            if not 44 <= member.size <= MAX_WAV:
                continue
            content = archive.extractfile(member).read()
            try:
                raw = subprocess.run(
                    ["ffmpeg", "-nostdin", "-v", "error", "-f", "wav", "-i", "pipe:0",
                     "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"],
                    input=content, capture_output=True, timeout=15, check=True,
                ).stdout
                duration_ms = len(raw) * 1000 // 32000
                normalized = io.BytesIO()
                with wave.open(normalized, "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(16000)
                    wav.writeframes(raw)
            except (OSError, ValueError, EOFError, wave.Error, subprocess.SubprocessError):
                continue
            if duration_ms < CROP_MS:
                continue
            clips.append({
                "config": language,
                "archive_member": PurePosixPath(member.name).name,
                "archive_ordinal": ordinal,
                "sha256": hashlib.sha256(content).hexdigest(),
                "source_duration_ms": duration_ms,
                "wav": base64.b64encode(normalized.getvalue()).decode("ascii"),
            })
            if len(clips) == count:
                break
    return clips


def fetch_prefix(config, count, archive_dir, timeout):
    url = f"{ARCHIVE}/{config}/audio/test.tar.gz"
    try:
        if archive_dir:
            local_path = archive_dir / f"{config}.test.tar.gz"
            with local_path.open("rb") as source:
                clips = read_prefix(source, count, config)
        else:
            request = Request(url, headers={
                "Range": f"bytes=0-{MAX_WIRE-1}",
                "Accept-Encoding": "identity",
                "User-Agent": "DubSyncQA-FLEURS/1.0",
            })
            with urlopen(request, timeout=timeout) as source:
                clips = read_prefix(source, count, config)
        if len(clips) != count:
            return config, clips, f"Found only {len(clips)} eligible test files; requested {count}."
        return config, clips, None
    except (OSError, ValueError, EOFError, tarfile.TarError) as error:
        return config, [], f"{type(error).__name__}: {error}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=CONFIGS, action="append",
                        help="Repeat for several languages. Defaults to hi_in, en_us, ta_in.")
    parser.add_argument("--per-language", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--timeout", type=int, default=25)
    parser.add_argument("--model", type=Path, default=ROOT / "web/models/tamil-vad.json")
    parser.add_argument("--archive-dir", type=Path,
                        help="Read pre-fetched pinned archives as CONFIG.test.tar.gz rather than using the network.")
    parser.add_argument("--probe-only", action="store_true",
                        help="Verify source and sample identities without a trained model.")
    args = parser.parse_args()
    configs = list(dict.fromkeys(args.config or ["hi_in", "en_us", "ta_in"]))
    if not args.probe_only and not args.model.is_file():
        parser.error("model file not found; train first or use --probe-only")
    with ThreadPoolExecutor(max_workers=3) as worker:
        chunks = list(worker.map(
            lambda config: fetch_prefix(config, args.per_language, args.archive_dir, args.timeout),
            configs,
        ))
    errors = {config: error for config, _, error in chunks if error}
    clips = [clip for _, matching, _ in chunks for clip in matching]
    if args.probe_only:
        for clip in clips:
            del clip["wav"]
    elif clips:
        try:
            completed = subprocess.run(
                ["node", "-e", NODE_RUNNER, str(ROOT), str(args.model.resolve())],
                input=json.dumps({"clips": clips, "crop_ms": CROP_MS}),
                text=True, capture_output=True, timeout=90, check=True,
            )
            clips = json.loads(completed.stdout)
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as error:
            print(f"Could not score clips with the browser classifier: {error}", file=sys.stderr)
            return 2
    summary = {}
    for config in configs:
        group = [clip for clip in clips if clip["config"] == config]
        summary[config] = {"sampled": len(group)}
        if not args.probe_only:
            summary[config]["speech_present_predictions"] = sum(clip["speech_detected"] for clip in group)
    print(json.dumps({
        "dataset": REPO, "dataset_card": CARD, "license": "CC BY 4.0", "revision": REVISION,
        "split": "test", "excerpt_ms": CROP_MS, "source": "official FLEURS test tar archive",
        "sampling": "first qualifying WAV archive members, decoded to mono PCM with a centered 2 s excerpt",
        "evaluation": "positive-only weak speech-presence probe on read utterances; no manual speech timestamps",
        "limits": "separate language clips, not Hindi-English code-switching, dubbing timing accuracy, or false-positive measurement",
        "mode": "probe" if args.probe_only else "browser_model_eval",
        "summary": summary, "errors": errors, "clips": clips,
    }, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
