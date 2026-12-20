# Dub Sync QA

A small review tool for dubbing editors. Given the expected dialogue timing as SRT and a dubbed **dialogue-only WAV**, it flags cue windows where audible activity starts early or late, ends early or late, is missing, or cannot be assigned confidently.

It shows which timestamps need a listen. It does not modify the audio.

## Try it

Python 3.9+; no API key or Python package installation.

```sh
python3 demo/make_fixture.py
python3 dub_sync_qa.py demo/expected.srt demo/dubbed.wav
python3 -m unittest -v
```

The fixture uses synthetic tones and silence, not real speech. The generated [report](demo/report.json) correctly flags four deliberately mistimed or missing cues out of five and leaves the on-time control unflagged. It also reports one unassigned span at 8.10–8.35 seconds.

| Cue | Expected start | Result |
| --- | ---: | --- |
| On-time control | 0.50 s | No flag |
| Late entrance | 2.00 s | Starts 300 ms late |
| Short delivery | 3.50 s | Ends 300 ms early |
| Missing line | 5.00 s | No activity found |
| Shifted line | 6.50 s | Starts and ends 200 ms late |

## Use your own files

1. Export expected dialogue windows as non-overlapping SRT cues.
2. Export the dubbed dialogue stem, not the music/effects mix, as mono 16-bit PCM WAV. Both exports should use the same timeline origin.
3. Run:

```sh
python3 dub_sync_qa.py expected.srt dubbed.wav --json > review.json
```

The default timing tolerance is 180 ms and the activity floor is −36 dBFS. Use `--tolerance-ms` and `--floor-db` to tune those values. `--fail-on-flags` exits 1 when the report needs review; invalid inputs exit 2.

## What the check measures

It scans the dialogue stem in 10 ms RMS windows, bridges short pauses, and associates detected activity with the strongest overlapping cue. Equal overlaps are flagged as ambiguous. The report includes expected and observed windows and signed start/end offsets so a reviewer can inspect a specific line.

This is a timing triage tool, not a lip-sync score, speech recognizer, or dubbing quality grade. Quiet speech, noise, music, overlapping dialogue, or mismatched timeline origins can produce misleading flags. Reviewers should decide whether each flagged line needs a fix. The synthetic fixture does not establish accuracy on real dialogue.

Inspired by public descriptions of [Spectral’s localization workflow](https://spectralstudios.ai/technology/). This is an independent prototype, not part of Spectral or Cynapto.

## Browser demo

Serve the `web/` directory from the repo root with `python3 -m http.server 8000 --directory web`
and open `http://localhost:8000`. **Try sample** runs the same five-cue fixture.
Clicking a cue jumps the local audio player to that time. The page does not upload
selected files. Run `node web/test.cjs` to confirm that browser scoring exactly
matches the checked-in Python report.
