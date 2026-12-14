# AAAI2027-CP-CMKD

**Class-Preserving Cross-Modal Knowledge Distillation: Adaptive Calibration and Consensus Learning**

**Accepted at AAAI 2027.**

This repository contains the classification code for CREMA-D, AVE, Kinetics-Sounds and CrisisMMD. Each launcher trains two unimodal teachers in parallel, then trains both students together and evaluates a separate best checkpoint for each branch.

[Setup](#setup) | [Datasets](#datasets) | [Training](#training) | [Evaluation](#evaluation) | [Configuration](#configuration)

## Setup

Use Linux, Bash and two visible NVIDIA GPUs. The reference setup uses PyTorch 2.7.1 with CUDA 12.6. Run the following commands from the same terminal.

```bash
git clone https://github.com/shicaiwei123/AAAI2027-CP-CMKD.git
cd AAAI2027-CP-CMKD
conda create -n cpcmkd python=3.12 -y
conda activate cpcmkd
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
nvidia-smi
```

## Datasets

Prepare only the dataset you plan to run. Data and model weights are not included. Use trusted sources for the precomputed pickle files and checkpoints.

### Download and extract

From the repository root, create a directory for the archives:

```bash
mkdir -p downloads
```

Open the Baidu Netdisk link in a browser. Save the archive under `downloads/` using the filename below. These are share pages, not direct ZIP URLs.

| Dataset | Baidu Netdisk | Extraction code | Local archive | Expected data root |
| --- | --- | --- | --- | --- |
| CREMA-D | [Download](https://pan.baidu.com/s/1yVdlXKPQHLCpAPHzhyJm5g) | `6ss9` | `CREMA-D-cp-cmkd.zip` | `datasets/cremad/CREMA-D/` |
| AVE | [Download](https://pan.baidu.com/share/init?surl=xRlJHzhI1Upc01UJGGccsQ&pwd=62wh) | `62wh` | `AVE.zip` | `datasets/ave/AVE_Dataset/` |
| Kinetics-Sounds | [Download](https://pan.baidu.com/s/1E9E7h1s5NfPYFXLa1INUJQ?pwd=rcts) | `rcts` | `KS.zip` | `datasets/ks/kinect_sound/` |
| CrisisMMD | [Download](https://pan.baidu.com/s/1SaYy7dYVXmRWJSfsddfgCw?pwd=3hnt) | `3hnt` | `CrisisMMD_v2.0.zip` | `datasets/mmd/CrisisMMD_v2.0/` |

Run only the extraction command for the ZIP you downloaded:

```bash
python -m zipfile -e downloads/CREMA-D-cp-cmkd.zip datasets/cremad
python -m zipfile -e downloads/AVE.zip datasets/ave
python -m zipfile -e downloads/KS.zip datasets/ks
python -m zipfile -e downloads/CrisisMMD_v2.0.zip datasets/mmd
```

### Expected layout

Check where the files landed before [setting paths](#set-paths). If AVE or KS extracts under a different folder name, use the parent of `Audio-1004-SE/` for AVE or the directory containing both `audio/` and `visual/` for KS.

```text
datasets/
  cremad/CREMA-D/
    Audio-299/<clip>.pkl
    Image-01-FPS/<clip>/
  ave/AVE_Dataset/
    Audio-1004-SE/<clip>.pkl
    Image-01-FPS-SE/<clip>/
    trainSet.txt
    valSet.txt
    testSet.txt
  ks/kinect_sound/
    audio/{train,test}/<class>/<clip>.wav
    visual/{train_img,val_img}/Image-01-FPS/<class>/<clip>/
  mmd/CrisisMMD_v2.0/
    data_image/
    agreed_label/task_humanitarian_text_img_agreed_lab_train.tsv
    agreed_label/task_humanitarian_text_img_agreed_lab_dev.tsv
    agreed_label/task_humanitarian_text_img_agreed_lab_test.tsv
```

- **CREMA-D:** use precomputed Audio-299 features, not raw WAV. The loader reads the [train and test CSVs](data/CREMAD) in this repository.
- **AVE:** keep the original split files and class order. The loader reads Audio-1004-SE features and selects three frames for student evaluation.
- **Kinetics-Sounds:** match WAV files to frame folders by clip ID. Each retained clip needs at least three frames. See the [33-class list](dataset/data/KineticSound/class.txt).
- **CrisisMMD:** use the reconstructed five-class humanitarian split with matching image and text labels, not the eight-class split. Each TSV needs `tweet_text`, `image` (relative to the dataset root) and `label`. Check the [label map](data/label_map.json) and [class counts](data/split_counts_agreed5.csv). The expected train/dev/test sizes are 6,126/998/955. These counts do not establish row-level identity with the original official splits.

### CrisisMMD only: prepare BERT

The text branch uses BERT base uncased. The visual branch trains MobileNetV2 from scratch.

```bash
export HF_ENDPOINT=https://hf-mirror.com
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="google-bert/bert-base-uncased",
    local_dir="pretrained/bert-base-uncased",
    allow_patterns=["config.json", "model.safetensors", "tokenizer*.json", "vocab.txt"],
)
PY
```

### Set paths

If your directories match the layout above, skip this step. Otherwise, set only the variables you need before running the launcher. Use absolute paths; no script edits are required.

```bash
export CREMAD_ROOT="/path/to/CREMA-D"
export AVE_ROOT="/path/to/AVE_Dataset"
export KS_ROOT="/path/to/kinect_sound"
export MMD_ROOT="/path/to/CrisisMMD_v2.0"
# Optional: override the default MMD split and BERT locations.
export SPLIT_ROOT="$MMD_ROOT/agreed_label"
export BERT_ROOT="$PWD/pretrained/bert-base-uncased"
```

## Training

Run **one** command at a time. The launchers use GPUs 0 and 1 for the teachers and GPU 0 for the students. To select another pair, edit `CUDA_VISIBLE_DEVICES` in the corresponding script. No teacher checkpoints are required in advance.

```bash
bash scripts/train_cremad_full.sh
bash scripts/train_ave_full.sh
bash scripts/train_ks_full_parallel.sh
bash scripts/train_crisismmd_full.sh
```

Each teacher trains for 100 epochs except the CrisisMMD text teacher (20 epochs). The joint student stage runs for 100 epochs. The scripts write checkpoints and logs to `results/<dataset>/<timestamp>/`.

## Evaluation

For standalone CrisisMMD evaluation, use [eval_crisismmd.py](eval_crisismmd.py) for overall accuracy or [eval_crisismmd_per_class.py](eval_crisismmd_per_class.py) for per-class results.

```bash
find results -type f \( -name eval.json -o -path '*/students/*/summary.json' \)
```

| Dataset | Expected test size | Student scores in the output JSON |
| --- | ---: | --- |
| CREMA-D | 744 | `audio_from_best_audio.overall`, `visual_from_best_visual.overall` |
| AVE | 402 | `audio_from_best_audio.overall`, `visual_from_best_visual.overall` |
| Kinetics-Sounds | 1,633 | `metrics.audio_student.overall`, `metrics.visual_student.overall` |
| CrisisMMD | 955 | `best_text.test_metrics.text_acc`, `best_visual.test_metrics.visual_acc` |

CREMA-D, AVE and KS reload `best_audio.pt` and `best_visual.pt` and write `eval.json`. These runs select checkpoints on **Test**, not an independent validation split. CREMA-D and AVE also used Test for coefficient selection. CrisisMMD selects on **Dev** and writes the final Test results to `students/FD_CrisisMMD_full/<run>/summary.json`.

KS randomly crops five seconds of audio even at test time. A standalone evaluation may therefore differ from the peak in the training log. Compare teachers and students from the same `eval.json`. For all datasets, verify sample counts before comparing runs: missing files can change the evaluated subset.

## Configuration

The student objective combines task supervision, alignment, correctness-aware entropy weighting for response and prototype consensus, and same-modality anchoring. Values are listed in Audio/Visual order (Text/Visual for CrisisMMD).

| Dataset | Response (SC) | Prototype (P) | Anchor (B) | Student learning rate |
| --- | ---: | ---: | ---: | ---: |
| CREMA-D | 0.1 / 0.5 | 0.3 / 0.3 | 0.3 / 0.1 | 0.01 / 0.01 |
| AVE | 0.1 / 0.3 | 0.3 / 0.3 | 0.3 / 0.1 | 0.01 / 0.01 |
| Kinetics-Sounds | 0.3 / 0.3 | 0.3 / 0.3 | 0.3 / 0.1 | 0.01 / 0.01 |
| CrisisMMD | 0.3 / 0.3 | 0.3 / 0.3 | 0.3 / 0.1 | 1e-5 / 0.01 |

The launchers keep alignment at 1.0, batch size at 64 and seed at 0. In [the audio-visual trainer](main_fd_repdistill_alignstudy.py), `_a` and `_v` override the shared SC and P defaults. The [CrisisMMD student trainer](main_fd_crisismmd_full_strict.py) uses shared SC and P weights with separate anchor weights after [teacher training](main_unimodality_crisismmd_strict.py).

## Acknowledgments

This implementation builds on FD-CMKD. The vendored RepDistiller code retains its [original BSD 2-Clause license](RepDistiller/LICENSE).
