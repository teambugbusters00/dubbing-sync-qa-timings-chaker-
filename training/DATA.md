# Training and evaluation data

This prototype learns speech presence, not Tamil words, transcripts, speaker identity, or lip sync timing. The supervised positive clips here are isolated Tamil words. Long dialogue and realistic background mixes are outside the scope of these results.

## Tamil speech (positive)

**Source:** [MLCommons Multilingual Spoken Words Corpus](https://mlcommons.org/datasets/multilingual-spoken-words/), Tamil (`ta`), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit: MLCommons and the contributors to [Mazumder et al., *Multilingual Spoken Words Corpus*](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/fe131d7f5a6b38b23cc967316c13dae2-Paper-round2.pdf). Prepared audio is decoded, resampled and center-cropped or zero-padded for this experiment. The repo does not contain the downloaded archives or training-set JSONL. The demo includes one explicitly attributed, converted example from the training split. Do not use the dataset to identify speakers.

Preparation downloads the official Opus train/dev/test and Tamil split CSVs from the [pinned Hugging Face release](https://huggingface.co/datasets/MLCommons/ml_spoken_words/tree/0bc9df68e92fd6bb54176bf7eb29e2b9e97cb218), and verifies the four SHA-256 digests in the script. The source contains 1,315 train, 288 dev and 281 test clips. The official partitions overlap by speaker (train/dev: 35, train/test: 35, dev/test: 38), so we select subgroups with **zero overlap** without moving individual clips across official partitions. The source speaker keys are used only for grouping and aren't written out. Dev is emitted as validation.

## Non-speech (negative)

By default, negatives are deterministic synthetic wideband and filtered noise, tones, harmonic sounds, chirps and pulsed noise, using separate seed namespaces per split. Duration and RMS are matched to the corresponding positive, so simple length or loudness is less informative. Synthetic negatives are deliberately easy to reproduce and don't represent a realistic dubbing audio distribution.

With `--esc10`, some generated negatives are replaced by environmental recordings from the [ESC-10 subset of Karol J. Piczak's ESC-50](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6). Only metadata rows marked `esc10=True` are used, under CC BY 4.0; the larger noncommercial ESC-50 collection is not used. Crying-baby clips are excluded. The included files are selected across categories, preserving the official source-disjoint folds: 30 from folds 1–3 for training, 10 from fold 4 for validation, 10 from fold 5 for testing. Each becomes a short active window, resampled and RMS aligned with its corresponding positive. The source filename in the prepared record links to original attribution in the dataset; analysis-ready clips and source audio stay local. Mixed-set results should report the real ESC-10 subset separately from synthetic negatives where possible.

## Reproduce

Requirements: Python 3.11+, curl, FFmpeg. The default positive caps are 240 train, 80 validation, 80 test, with the same total number of negatives per split. Follow the CLI to cache the approximately 12.6 MB of Tamil audio and split archives once. The ESC-10 option needs additional downloads.

```sh
python training/prepare_dataset.py \
  --cache-dir /tmp/dub-training-cache \
  --output-dir /tmp/dub-training-mixed \
  --esc10 --workers 6
```

Omit `--esc10` for synthetic-only negatives. Add `--offline` to use an existing verified cache without network access. Each `train.jsonl`, `validation.jsonl` and `test.jsonl` row has `id`, `source`, a binary `label` (1=speech), and `pcm` containing Base64 little-endian signed 16-bit mono PCM at 16 kHz (16,000 samples, no WAV header). `dataset_manifest.json` records hashes, counts, revisions and grouping details. FFmpeg version may affect decoded bytes across systems.


## Google FLEURS extension

The multilingual workflow adds separately read Hindi (`hi_in`) and US English
(`en_us`) from the [Google FLEURS dataset](https://huggingface.co/datasets/google/fleurs),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), pinned to revision
`70bb2e84b976b7e960aa89f1c648e09c59f894dd`. It uses a deterministic prefix
sample: six train and four test clips per language. Training and test use their
official respective archives, with no exact audio fingerprint overlap; validation
continues to use the Tamil pilot split. FLEURS clips are converted to mono
16 kHz and cropped to one second. The test score is a small clip-level check,
not a benchmark of Hindi, English, or code-switched dialogue.

```sh
python training/add_fleurs.py --input-dir /tmp/dub-training-mixed   --out /tmp/dub-training-multilingual --train-per-language 6 --test-per-language 4
node training/train.cjs /tmp/dub-training-multilingual /tmp/dub-output
```

Add `--silero` to the Node command after installing the exact dependencies in
the workflow to include the pretrained comparison.
