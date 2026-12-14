#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."
DATA_ROOT="${MMD_ROOT:-$PWD/datasets/mmd/CrisisMMD_v2.0}"
SPLIT_ROOT="${SPLIT_ROOT:-$DATA_ROOT/agreed_label}"
BERT_ROOT="${BERT_ROOT:-$PWD/pretrained/bert-base-uncased}"
RUN_ROOT="./results/crisismmd/$(date +%Y%m%d_%H%M%S)"
export CUDA_VISIBLE_DEVICES=0,1
export PYTHONPATH="$PWD"
export HF_ENDPOINT=https://hf-mirror.com

# Text teacher: 20 epochs. Visual teacher: 100 epochs, no pretrained weights.
python main_unimodality_crisismmd_strict.py \
  --dataset CRISISMMD --modality text --text_learning_rate 1e-5 \
  --data_root "$DATA_ROOT" --split_root "$SPLIT_ROOT" --bert_model_name "$BERT_ROOT" \
  --ckpt_path "$RUN_ROOT/teachers" --logs_path "$RUN_ROOT/logs" &
text_pid=$!

python main_unimodality_crisismmd_strict.py \
  --dataset CRISISMMD --modality visual --visual_learning_rate 0.01 \
  --data_root "$DATA_ROOT" --split_root "$SPLIT_ROOT" --bert_model_name "$BERT_ROOT" \
  --ckpt_path "$RUN_ROOT/teachers" --logs_path "$RUN_ROOT/logs" &
visual_pid=$!

wait "$text_pid"
wait "$visual_pid"
text_teacher=("$RUN_ROOT"/teachers/unimodality-text/*/best.pt)
visual_teacher=("$RUN_ROOT"/teachers/unimodality-visual/*/best.pt)

# Full trains 100 epochs, selects on Dev and evaluates the selected checkpoints.
python main_fd_crisismmd_full_strict.py \
  --dataset CRISISMMD \
  --data_root "$DATA_ROOT" --split_root "$SPLIT_ROOT" --bert_model_name "$BERT_ROOT" \
  --text_teacher_path "${text_teacher[0]}" --visual_teacher_path "${visual_teacher[0]}" \
  --text_learning_rate 1e-5 --visual_learning_rate 0.01 \
  --logit_kd_weight 0.3 --feature_consensus_weight 0.3 \
  --baseline_kl_weight_text 0.3 --baseline_kl_weight_visual 0.1 \
  --ckpt_path "$RUN_ROOT/students" --logs_path "$RUN_ROOT/logs"
