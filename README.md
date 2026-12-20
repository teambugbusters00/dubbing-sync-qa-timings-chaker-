# Dub Sync QA

A small review tool for dubbing editors. Given the expected dialogue timing as SRT and a dubbed **dialogue-only WAV**, it flags cue windows where audible activity starts early or late, ends early or late, is missing, or cannot be assigned confidently.

It shows which timestamps need a listen. It does not modify the audio.

## Why this exists

[Spectral’s technology overview](https://spectralstudios.ai/technology/) describes a dubbing workflow that preserves delivery and timing across languages. [Cynapto’s public Tamil QC Lead posting](https://in.indeed.com/viewjob?jk=56e78efe278581d2) describes reviewers checking dubbed audio and keeping track of recurring issues. Those sources point to a useful question: can we show a reviewer where to listen first, even when sound effects are louder than the dialogue?

Dub Sync QA compares detected speech with the expected cue windows and gives reviewers timestamps and replay, rather than trying to approve a dub. This is an independent prototype, not a claim about gaps in Cynapto or Spectral's internal tools.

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

## Browser demo

Open the [live demo](https://dub-sync-qa.onrender.com), or serve the `web/` directory from the repo root with `python3 -m http.server 8000 --directory web` and open `http://localhost:8000`.

- **Try tone sample** runs the five-cue energy baseline test.
- **Compare speech sample** runs both detectors on the same 10.8-second clip. It includes generated speech, a deliberately late cue, a missing line replaced by a tone, and a second tone outside any cue.
- **Analyze files** takes your own SRT and mono 16-bit PCM WAV. Choose **AI speech + baseline comparison** to see the two sets of flags side by side. Select the timestamp to listen from that cue, or download the JSON review.

The AI mode uses the pretrained [Silero VAD v5](https://github.com/snakers4/silero-vad) model, a pinned ONNX artifact from [vad-web](https://docs.vad.ricky0123.com/user-guide/browser/), with ONNX Runtime Web. It estimates where speech starts and stops; it does not transcribe, identify a speaker, check translation, or measure lip-sync. Both modes use the same cue matcher and timing tolerance. The AI model runs in the browser; the page fetches pinned model and runtime assets from jsDelivr only when AI mode runs. Selected audio and subtitles are not uploaded. AI mode accepts clips up to three minutes. If the model cannot load, use the energy baseline.

### What changed

Two labeled 10.8-second clips use the same three cues and 250 ms tolerance. Only the interfering sound changes.

| Synthetic probe | Energy baseline | Silero v5 |
| --- | ---: | ---: |
| Tone | 2/3 cue flag sets | 3/3 cue flag sets |
| Seeded broadband noise | 2/3 cue flag sets | 3/3 cue flag sets |

The baseline treated the sound in the missing line as dialogue. Silero v5 flagged that cue as missing and still caught the deliberately late line. See [the evaluation notes](demo/speech_qa/README.md) for the fixture, scoring and model comparison.

### Reproduce the checks

```sh
python3 -m unittest -v
node web/test.cjs
python3 demo/speech_qa/make_fixture.py /tmp/dub-speech-fixture
node demo/speech_qa/score.cjs /tmp/dub-speech-fixture
```

The speech fixture generator needs an FFmpeg build with Flite. To score the AI run as well, click **Compare speech sample**, download its JSON report, and pass that report's path as the second argument to `score.cjs`. The score counts exact matches against each cue’s expected flag set. This is a controlled regression check, not an estimate of accuracy on studio mixes or any particular language.


## Custom multilingual speech pilot

The GitHub Actions workflow trains a small logistic detector on open Tamil word recordings, a small set of Hindi and US English FLEURS excerpts, and separate non-speech examples. Browser inference uses the same 32 ms feature extraction as training. Train, validation, and test are separate; validation chooses the cutoff and the untouched test is used for comparison with the energy baseline and pretrained Silero v5. Only weights and aggregate metrics go to the browser, not training clips.

See [dataset and evaluation details](training/DATA.md). This pilot detects speech presence, not Tamil words or speakers. The held-out test measures clip-level detection, not exact dialogue timing or multilingual dubbing quality. Silero remains available separately.
