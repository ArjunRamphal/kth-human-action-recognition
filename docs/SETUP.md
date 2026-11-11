# Colab setup and workspace

## 1. Prepare the runtime

Open [Human_Action_Recognition.ipynb in Google Colab](https://colab.research.google.com/github/ArjunRamphal/kth-human-action-recognition/blob/master/notebooks/Human_Action_Recognition.ipynb). Select a GPU under **Runtime > Change runtime type**. The code falls back to CPU when CUDA is unavailable, although full training will be slower.

The notebook imports `google.colab.drive` and asks to mount your own Google Drive. It is designed for Colab; installing the dependency file alone does not make the unchanged Drive-mount cells work in a local Jupyter session.

Check that `torch` and `torchvision` import successfully in the runtime. If they are missing, use a matching pair from the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

Install any missing analysis dependencies in a separate Colab cell:

```python
%pip install optuna opencv-python Pillow tqdm numpy matplotlib seaborn scikit-learn
```

The root `requirements.txt` lists the full dependency set for an environment you manage. It is a dependency list, not a lock file for the original experiment.

## 2. Prepare KTH videos

Get the action archives from the [official KTH action database](https://www.csc.kth.se/cvap/actions/). Follow its dataset use and attribution terms. The dataset is separate from the repository's code license.

Extract the AVI files into six action folders in Google Drive. The default workspace is `/content/drive/MyDrive/comp703_project`:

| Folder under `comp703_project/raw_kTH/` | Contents |
| --- | --- |
| `boxing/` | Boxing AVI files |
| `handclapping/` | Handclapping AVI files |
| `handwaving/` | Handwaving AVI files |
| `jogging/` | Jogging AVI files |
| `running/` | Running AVI files |
| `walking/` | Walking AVI files |

Keep the KTH filenames, for example `person11_boxing_d1_uncomp.avi`. Subject and action names are parsed from the filename. The expected subject tokens use two digits, such as `person01` and `person11`.

To use another mounted workspace, run this once before any project stages:

```python
import os
os.environ['KTH_PROJECT_DIR'] = '/content/drive/MyDrive/my_kth_workspace'
```

Each stage reads this variable and uses the original Drive path when it is unset. Mounting still occurs at `/content/drive`.

## 3. Execute the five stages

Run the notebook from top to bottom. New markdown cells identify each stage and explain its purpose.

| Stage | Required input | Completion check |
| --- | --- | --- |
| 1. Dataset profiling | AVI files under `raw_kTH/` | Three partition lists in `train_test_splits/kth_official_splits.json` |
| 2. Feature extraction | Split JSON and AVI files | Feature arrays under all three `processed_features/` partitions |
| 3. Recurrent training | Training and validation feature arrays | Four `best_*_baseline.pth` files and matching JSON files in `models/` |
| 4. Advanced training | Training and validation feature arrays | `best_transformer_tuned.pth`, `best_bidirectional_ssm_tuned.pth`, and matching JSON files |
| 5. Validation benchmarking | Validation features and six checkpoints | `reports/final_benchmarking_metrics.json` and `reports/six_panel_confusion_matrix_grid.png` |

The first feature extraction run downloads pretrained MobileNetV2 weights. Feature extraction and all training stages require additional runtime and storage beyond opening the notebook.

Optuna runs 15 trials for each of six models, with 8 training epochs per trial. The selected models are then trained for 30 epochs each. Avoid rerunning the training cells merely to view their saved outputs: reruns overwrite files with the same checkpoint and report names.

## 4. Checkpoint configuration

New training runs save a JSON configuration beside each `.pth` checkpoint. Keep each weights/configuration pair together. Benchmarking uses those settings to reconstruct the trained architecture, avoiding mismatches when a new Optuna search chooses different dimensions or layers.

For checkpoints from the original experiment that have no JSON sidecar, benchmarking prints a `[LEGACY]` message and uses the explicit settings from that experiment. This compatibility path is appropriate only for those historical weights. Rerun training to create matching configuration files for new models.

Missing validation features now stop benchmarking with an error. The notebook no longer substitutes random arrays for missing evaluation data. Incorrect feature dimensions also produce an error. Missing weights produce a checkpoint-specific error.

## Troubleshooting

| Issue | Check |
| --- | --- |
| No AVI files found | Confirm the workspace path, folder layout, and lowercase `.avi` extension. |
| Missing split JSON | Complete stage 1 before stage 2. |
| No features found for a partition | Check the subject filename tokens and complete stage 2. |
| Checkpoint size mismatch | Keep the matching JSON sidecar with the weights; historical defaults do not describe arbitrary reruns. |
| Colab runtime disconnected | Reconnect, remount Drive, and check which generated files completed before restarting expensive stages. |

## Verification scope

Repository checks compile every code cell, validate the notebook structure, compare model definitions with the original version, and exercise selected data and model paths using temporary inputs. These checks do not reproduce training accuracy. The KTH dataset and original checkpoint files are not available in the repository.
