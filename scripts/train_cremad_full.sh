#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."
DATA_ROOT="${CREMAD_ROOT:-$PWD/datasets/cremad/CREMA-D}"
RUN_ROOT="./results/cremad/$(date +%Y%m%d_%H%M%S)"
export CUDA_VISIBLE_DEVICES=0,1

# Train the two teachers from scratch on separate GPUs.
python main_unimodality.py \
  --dataset CREMAD --modality audio --num_frame 1 \
  --data_root "$DATA_ROOT" --learning_rate 0.01 \
  --ckpt_path "$RUN_ROOT/teachers" --logs_path "$RUN_ROOT/logs" &
audio_pid=$!

python main_unimodality.py \
  --dataset CREMAD --modality visual --num_frame 1 \
  --data_root "$DATA_ROOT" --learning_rate 0.01 \
  --ckpt_path "$RUN_ROOT/teachers" --logs_path "$RUN_ROOT/logs" &
visual_pid=$!

wait "$audio_pid"
wait "$visual_pid"
audio_teacher=("$RUN_ROOT"/teachers/unimodality-audio/*/best.pt)
visual_teacher=("$RUN_ROOT"/teachers/unimodality-visual/*/best.pt)

# Train both students: T + A + ent(SC+P) + B.
python main_fd_repdistill_alignstudy.py \
  --dataset CREMAD --num_frame 1 --audio_path "$DATA_ROOT/Audio-299" --visual_path "$DATA_ROOT" \
  --audio_teacher_path "${audio_teacher[0]}" --visual_teacher_path "${visual_teacher[0]}" \
  --learning_rate 0.01 \
  --logit_kd_weight_a 0.1 --feature_consensus_weight_a 0.3 --baseline_kl_weight_a 0.3 \
  --logit_kd_weight_v 0.5 --feature_consensus_weight_v 0.3 --baseline_kl_weight_v 0.1 \
  --ckpt_path "$RUN_ROOT/students" --logs_path "$RUN_ROOT/logs"

# Reload the selected Audio/Visual checkpoints for evaluation.
student=("$RUN_ROOT"/students/FD_alignstudy/*)
python eval_cremad_alignstudy_ckpts.py --exp_dir "${student[0]}" \
  --audio_path "$DATA_ROOT/Audio-299" --visual_path "$DATA_ROOT" --output_json "$RUN_ROOT/eval.json"
