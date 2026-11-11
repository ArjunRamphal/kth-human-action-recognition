# Experiment notes

## What the recorded results measure

The retained notebook outputs show six models evaluated on 192 validation videos. The same validation partition is used by Optuna and by final checkpoint selection. The final scores are therefore model-selection results, not performance on an untouched test set.

The subject split is explicit and disjoint:

| Partition | Subjects |
| --- | --- |
| Training | 11, 12, 13, 14, 15, 16, 17, 18 |
| Validation | 01, 04, 19, 20, 21, 23, 24, 25 |
| Testing | 02, 03, 05, 06, 07, 08, 09, 10, 22 |

Stage 2 extracts features for all three groups. Stage 5 reads `processed_features/validation/`; it does not consume `processed_features/testing/`.

The notebook treats each AVI file as one sample. It does not use the start/end subsequence annotations in KTH's `00sequences.txt`. Its results should not be treated as a reproduction of an official subsequence-level benchmark.

## Model and feature details

- MobileNetV2 supplies spatial embeddings with its classifier replaced by an identity layer.
- Frame sampling uses `max(1, total_frames // 30)` as its stride and stops after 30 sampled frames. This is not exact interpolation across both endpoints of every video. Short clips are zero-padded.
- The recurrent baselines are RNN, GRU, LSTM, and BiLSTM classifiers.
- The Transformer operates on the extracted feature sequence rather than raw image patches.
- The bidirectional selective SSM is a custom PyTorch implementation. The original report uses the label "Mamba"; the notebook does not import a Mamba library or specialised Mamba kernels.
- Reported F1 is weighted by class support. Latency is elapsed model execution time divided by the number of evaluated sequences, rather than a separate single-video latency benchmark.

## Reproducibility

The split JSON records the paths discovered in a workspace. The original pipeline does not fix all random seeds or persist Optuna study databases. Initialisation, trial sampling, data-loader order, runtime versions, and hardware can change scores between runs. A 15-trial search is a fixed search budget, not a guarantee of finding the best possible parameters.

The dependency list is not the original environment lock. Preserve package versions, the dataset version, split JSON, checkpoint/configuration pairs, and run settings when recording a new experiment.

The PDF report and saved notebook outputs remain a record of the original experiment. The report text has not been rewritten to reflect later cleanup; student numbers have been removed while author names and the research content are retained.

## Rerun fixes in the organised notebook

1. `KTH_PROJECT_DIR` can override the default Google Drive workspace in every stage.
2. Training saves the selected architecture settings next to each checkpoint. Benchmarking reconstructs models from these settings when present.
3. Original checkpoint settings remain available as an explicitly labelled fallback for historical weights without sidecar files.
4. Benchmarking stops when real labelled validation features are unavailable and rejects arrays with the wrong feature width. It no longer creates synthetic evaluation data silently.
5. Initial checkpoint selection accepts the first validation score even if it is zero.

The sequence-model definitions, training epoch counts, search spaces, trial budgets, and recorded outputs are retained. Repository verification checks functionality using temporary data; it does not establish a new KTH accuracy result.
