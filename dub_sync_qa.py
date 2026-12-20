"""Check dialogue-stem activity against expected SRT cue timing."""
import argparse
import json
import math
import re
import struct
import wave
from dataclasses import dataclass
from pathlib import Path

STAMP = r"(\d{2,}):([0-5]\d):([0-5]\d)[,.](\d{3})"
TIMING = re.compile(r"^" + STAMP + r"\s*-->\s*" + STAMP + r"(?:\s+.*)?$")


@dataclass(frozen=True)
class Cue:
    number: int
    start: int
    end: int
    text: str


def read_srt(path):
    def ms(parts):
        h, m, s, frac = map(int, parts)
        return ((h * 60 + m) * 60 + s) * 1000 + frac

    cues = []
    source = path.read_text(encoding="utf-8-sig").strip()
    for block in re.split(r"\n[ \t]*\n", source):
        lines = block.splitlines()
        match = TIMING.fullmatch(lines[1].strip()) if len(lines) >= 3 else None
        if not match or not lines[0].strip().isdigit():
            raise ValueError("Expected a numbered SRT cue with start and end timestamps")
        start, end = ms(match.groups()[:4]), ms(match.groups()[4:])
        if end <= start or (cues and start < cues[-1].end):
            raise ValueError("SRT cues must be ordered, positive-duration, and non-overlapping")
        cues.append(Cue(int(lines[0]), start, end, "\n".join(lines[2:])))
    if not cues:
        raise ValueError("Expected at least one SRT cue")
    return cues


def detect_activity(path, floor_db=-36, min_activity_ms=100, merge_gap_ms=120):
    """Measure 10 ms RMS windows; bridge short quiet gaps within a line."""
    spans = []
    with wave.open(str(path), "rb") as src:
        rate = src.getframerate()
        if src.getnchannels() != 1 or src.getsampwidth() != 2 or rate < 1000:
            raise ValueError("Expected a mono, 16-bit PCM dialogue-stem WAV at >=1 kHz")
        step = max(1, round(rate / 100))
        count = src.getnframes()
        threshold = 32768 * 10 ** (floor_db / 20)
        frame, start = 0, None
        while frame < count:
            raw = src.readframes(step)
            if not raw:
                raise ValueError("WAV frame data is truncated")
            samples = tuple(value for (value,) in struct.iter_unpack("<h", raw))
            active = sum(x*x for x in samples) >= threshold*threshold*len(samples)
            if active and start is None:
                start = frame
            elif not active and start is not None:
                spans.append((round(start * 1000 / rate), round(frame * 1000 / rate)))
                start = None
            frame += len(samples)
        if start is not None:
            spans.append((round(start * 1000 / rate), round(frame * 1000 / rate)))
    merged = []
    for lo, hi in spans:
        if merged and lo - merged[-1][1] <= merge_gap_ms:
            merged[-1] = (merged[-1][0], hi)
        else:
            merged.append((lo, hi))
    return [(lo, hi) for lo, hi in merged if hi-lo >= min_activity_ms], round(count * 1000 / rate)


def review(cues, activity, duration, tolerance=180, edge_pad=450):
    # Attribute a segment only to the cue it overlaps most. Exact ties are left
    # for review rather than silently assigning audio to either line.
    assigned = [[] for _ in cues]
    unmatched, uncertain = [], {i: [] for i in range(len(cues))}
    for lo, hi in activity:
        scored = []
        for i, c in enumerate(cues):
            overlap = min(hi, c.end) - max(lo, c.start)
            if overlap > 0:
                scored.append((overlap, i))
        if not scored:
            distances = [(max(lo-c.end, c.start-hi, 0), i) for i, c in enumerate(cues)]
            nearest = min(d for d, _ in distances)
            scored = [(1, i) for d, i in distances if d == nearest and d <= edge_pad]
        if not scored:
            unmatched.append([lo, hi])
            continue
        best = max(score for score, _ in scored)
        winners = [i for score, i in scored if score == best]
        if len(winners) == 1:
            assigned[winners[0]].append((lo, hi))
        else:
            for i in winners:
                uncertain[i].append([lo, hi])

    rows = []
    for i, c in enumerate(cues):
        spans = assigned[i]
        observed = [spans[0][0], spans[-1][1]] if spans else None
        flags, offsets = [], None
        if c.end > duration:
            flags.append("reference_extends_past_audio")
        if uncertain[i]:
            flags.append("ambiguous_activity")
        if not observed and not uncertain[i] and c.start < duration:
            flags.append("missing_activity")
        if observed:
            ds, de = observed[0] - c.start, observed[1] - c.end
            offsets = {"start_ms": ds, "end_ms": de}
            if abs(ds) > tolerance:
                flags.append("late_start" if ds > 0 else "early_start")
            if abs(de) > tolerance:
                flags.append("late_end" if de > 0 else "early_end")
        rows.append({"cue":c.number,"text":c.text,"expected_ms":[c.start,c.end],
                     "observed_ms":observed,"offsets":offsets,"flags":flags,
                     "ambiguous_segments_ms":uncertain[i]})
    return {"audio_duration_ms":duration,"tolerance_ms":tolerance,"cues":rows,
            "review_cues":sum(bool(r["flags"]) for r in rows),
            "unassigned_activity_ms":unmatched}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("expected_srt", type=Path)
    ap.add_argument("dubbed_wav", type=Path)
    ap.add_argument("--tolerance-ms", type=int, default=180)
    ap.add_argument("--floor-db", type=float, default=-36)
    ap.add_argument("--json", action="store_true", help="Print machine-readable evidence")
    ap.add_argument("--fail-on-flags", action="store_true", help="Exit 1 when review is needed")
    args = ap.parse_args(argv)
    if args.tolerance_ms < 0 or not math.isfinite(args.floor_db) or not -100 <= args.floor_db <= 0:
        ap.error("Tolerance must be non-negative and floor must be between -100 and 0 dBFS")
    try:
        cues = read_srt(args.expected_srt)
        spans, duration = detect_activity(args.dubbed_wav, args.floor_db)
        result = review(cues, spans, duration, args.tolerance_ms)
    except (OSError, ValueError, EOFError, wave.Error, struct.error) as exc:
        ap.error(str(exc))
    result["activity_floor_dbfs"] = args.floor_db
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"{result['review_cues']}/{len(cues)} cues flagged for review")
        for row in result["cues"]:
            issue = ", ".join(row["flags"]) or "OK"
            print(f"{row['cue']:>3} {row['expected_ms'][0]/1000:7.2f}s   {issue}")
        if result["unassigned_activity_ms"]:
            print(f"Unassigned activity (ms): {result['unassigned_activity_ms']}")
    return int(args.fail_on_flags and bool(result["review_cues"] or result["unassigned_activity_ms"]))


if __name__ == "__main__":
    raise SystemExit(main())
