# KTH Human Action Recognition

A Google Colab project comparing six sequence models for video-based human action recognition: **RNN, GRU, LSTM, BiLSTM, Transformer, and a custom bidirectional selective state space model**. Developed for **COMP703** at the University of KwaZulu-Natal.

The pipeline extracts frame features with a pretrained MobileNetV2 backbone and trains sequence classifiers on the six KTH actions: boxing, handclapping, handwaving, jogging, running, and walking.

## Run the project

1. [Open the notebook in Google Colab](https://colab.research.google.com/github/ArjunRamphal/kth-human-action-recognition/blob/master/notebooks/Human_Action_Recognition.ipynb) and select a GPU runtime.
2. Download the videos from the [official KTH dataset page](https://www.csc.kth.se/cvap/actions/) and prepare the Google Drive workspace described in [SETUP.md](docs/SETUP.md).
3. Check the dependencies, then run the notebook's five stages in order.

The dataset, extracted features, and trained checkpoints are not included in this repository. Training requires your own prepared workspace and can take substantially longer than inspecting the saved notebook outputs.

## Pipeline

| Stage | Work performed | Generated files |
| --- | --- | --- |
| 1. Profile and split | Assign AVI files to disjoint subject groups | `train_test_splits/kth_official_splits.json` |
| 2. Extract features | Sample up to 30 frames per video and create MobileNetV2 embeddings | `processed_features/{training,validation,testing}/*.npy` |
| 3. Train recurrent models | Search 15 Optuna trials per architecture, then train for 30 epochs | Four baseline checkpoints, configuration files, and loss curves |
| 4. Train advanced models | Search 15 trials per architecture, then train for 30 epochs | Transformer and bidirectional SSM checkpoints, configurations, and curves |
| 5. Benchmark | Compare all six models on the validation partition | Metrics JSON and a six-panel confusion matrix |

Each video becomes a `30 x 1280` feature matrix. Short sequences are zero-padded. The state space model is implemented directly in PyTorch; the report labels it "Mamba", but it does not use the external `mamba-ssm` package.

## Recorded validation results

These scores are retained from the original notebook run on **192 validation videos**. They have not been reproduced by retraining during repository cleanup.

| Model | Accuracy (%) | Weighted F1 (%) |
| --- | ---: | ---: |
| RNN | 79.69 | 79.36 |
| GRU | 80.73 | 80.31 |
| LSTM | 79.69 | 79.89 |
| BiLSTM | 83.85 | 83.72 |
| Transformer | 86.98 | 87.14 |
| Bidirectional SSM | 88.02 | 88.25 |

The validation data is also used for hyperparameter selection and checkpoint selection. These figures therefore describe validation performance, rather than an independent test result. The pipeline prepares a testing partition, but the final benchmarking stage currently reads validation features. See [EXPERIMENT_NOTES.md](docs/EXPERIMENT_NOTES.md) for interpretation and rerun details.

## Repository layout

| Path | Purpose |
| --- | --- |
| [notebooks/Human_Action_Recognition.ipynb](notebooks/Human_Action_Recognition.ipynb) | Five-stage workflow with original outputs and stage descriptions |
| [requirements.txt](requirements.txt) | Python dependencies |
| [docs/SETUP.md](docs/SETUP.md) | Colab, dataset, workspace, and checkpoint setup |
| [docs/EXPERIMENT_NOTES.md](docs/EXPERIMENT_NOTES.md) | Evaluation scope, reproducibility, and rerun fixes |
| [docs/Human_Action_Recognition_Report.pdf](docs/Human_Action_Recognition_Report.pdf) | Original project report, with student numbers removed |
| [docs/COMP703_Project_Brief.pdf](docs/COMP703_Project_Brief.pdf) | University project brief |
| [LICENSE](LICENSE) | MIT license for the repository code |

## Project team

- Arjun Ramphal
- Darian Robert
- Lokadi Naicker
- Keolin Naicker
