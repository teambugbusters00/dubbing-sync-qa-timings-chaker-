#!/usr/bin/env python3
"""Generate a labeled mono WAV and matching SRT, using FFmpeg with Flite."""
from array import array
from math import pi, sin
from pathlib import Path
import argparse
import json
import random
import subprocess
import sys
import wave

RATE = 16000
TOTAL = 10_800
TOLERANCE = 250
PHRASES = (
    ("The morning train is here.", 600, 0),
    ("Wait for the second bell.", 3400, 420),
)
MISSING = (7000, 8450)
EXTRA = (9600, 10100)


def speech(text):
    samples = array("h")
    samples.frombytes(subprocess.check_output([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        f"flite=text={text}:voice=slt",
        "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-",
    ]))
    if sys.byteorder != "little":
        samples.byteswap()
    # Trim Flite's near-silent tail/lead in 10 ms windows. These are fixture
    # placement bounds, not hand annotations of individual phonemes.
    step = RATE // 100
    audible = [i for i in range(0, len(samples), step)
               if max(map(abs, samples[i:i + step]), default=0) >= 500]
    return samples[audible[0]:audible[-1] + step]


def stamp(ms):
    minutes, rem = divmod(ms, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"00:{minutes:02}:{seconds:02},{millis:03}"


def main(out, interference):
    out.mkdir(parents=True, exist_ok=True)
    pcm = array("h", [0]) * (TOTAL * RATE // 1000)
    cues = []
    for text, expected, delay in PHRASES:
        voice = speech(text)
        duration = len(voice) * 1000 // RATE
        offset = (expected + delay) * RATE // 1000
        pcm[offset:offset + len(voice)] = voice
        cues.append((expected, expected + duration, text))
    cues.append((*MISSING, "This line was not recorded."))
    # A pure tone occupying a missing line, plus an isolated tone between
    # subtitle cues. Both are loud enough to trigger the energy baseline.
    rng = random.Random(3107)
    for lo, hi in [MISSING, EXTRA]:
        start, end = lo * RATE // 1000, hi * RATE // 1000
        for i in range(start, end):
            ramp = min(1, (i - start) / 320, (end - i) / 320)
            effect = sin(2 * pi * 440 * i / RATE) if interference == "tone" else rng.uniform(-1, 1)
            pcm[i] = round(7000 * ramp * effect)
    if sys.byteorder != "little":
        pcm.byteswap()
    with wave.open(str(out / "fixture.wav"), "wb") as output:
        output.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        output.writeframes(pcm.tobytes())
    cue_text = "\n\n".join(f"{i}\n{stamp(a)} --> {stamp(b)}\n{text}"
                           for i, (a, b, text) in enumerate(cues, 1))
    (out / "fixture.srt").write_text(cue_text + "\n", encoding="utf-8")
    (out / "labels.json").write_text(json.dumps({
        "tolerance_ms": TOLERANCE, "flags_by_cue": [[], ["late_start", "late_end"], ["missing_activity"]],
        "interference": interference, "nonspeech_windows_ms": [MISSING, EXTRA]
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=Path("speech-fixture"))
    parser.add_argument("--interference", choices=["tone", "noise"], default="tone")
    args = parser.parse_args()
    main(args.out, args.interference)
