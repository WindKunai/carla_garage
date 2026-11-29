#!/bin/bash
#SBATCH --account=your_partition            # <-- edit: cluster account/project
#SBATCH --job-name=tfpp-garage
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --time=5-12:00:00
#SBATCH --gres=gpu:4                         # <-- edit: GPUs the account allows
#SBATCH --mem=64gb
#SBATCH --cpus-per-task=16
#SBATCH -o %x_%a_%A.out                      # <-- stdout/stderr, adjust if you want a fixed dir
#SBATCH -e %x_%a_%A.out
#SBATCH --partition=GPUQ                     # <-- edit
#SBATCH --constraint=(a100|h100)             # <-- edit/remove if your cluster has e.g. A100s only

# IMPORTANT: Start this script from within team_code folder, otherwise it will not work
# All paths overridable via environment, e.g.:
#   sbatch --setenv=PROJECT_ROOT=/data/me TEMPORAL_GARAGE_ROOT=... slurm_train_yours.sh
# (use your cluster's env-var mechanism, or just edit the defaults below)

export PROJECT_ROOT=${PROJECT_ROOT:-/home/USER/temporal_garage}
export DATASET=data_train            # clean dataset root you created locally (only the 38 scenario dirs)
export LOGDIR=${LOGDIR:-$PROJECT_ROOT/results/training}

# Pretrained base model (finetune instead of scratch). Comment if training from scratch.
export LOAD_FILE=${LOAD_FILE:-$PROJECT_ROOT/pretrained/model_0030_0.pth}

export NGPUS=$(echo $SLURM_JOB_GPUS | grep -oP [0-9]+ | wc -l)
export BATCH_SIZE=$((32 / $NGPUS))
echo NGPUS: $NGPUS
echo Per-GPU batch size: $BATCH_SIZE

pwd
export PYTHONPATH="${PROJECT_ROOT}/carla_python_api:${PYTHONPATH}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=1

LOAD_ARGS=""
if [ -n "$LOAD_FILE" ] && [ -f "$LOAD_FILE" ]; then
    LOAD_ARGS="--load_file $LOAD_FILE"
fi

# From the predecessor's slurm_train.sh (kept flags: temporal fusion + trajectory,
# matches the repo config.json defaults):
torchrun --nnodes=1 --nproc_per_node=$NGPUS --max_restarts=0 --rdzv_backend=c10d \
    train.py --id $SLURM_JOB_NAME \
    --use_disk_cache 1 \
    --crop_image 1 \
    --seed 0 \
    --epochs 31 \
    --batch_size $BATCH_SIZE \
    --use_temporal_fusion 1 \
    --use_recurrent_training 0 \
    --use_temporal_self_attn 0 \
    --temporal_fusion_layers 4 \
    --temporal_fusion_heads 4 \
    --seq_len 2 \
    --seq_step 1 \
    --lidar_seq_len 1 \
    --lidar_step_size 1 \
    --use_trajectory_prediction 1 \
    --trajectory_decoder_layers 1 \
    --trajectory_loss_type huber \
    --use_trajectory_target_speed_mask 1 \
    --trajectory_pred_len 6 \
    --trajectory_step_size 2 \
    --trajectory_modes 6 \
    --use_semantic 1 \
    --use_bev_semantic 1 \
    --use_depth 1 \
    --detect_boxes 1 \
    --use_controller_input_prediction 1 \
    --use_wp_gru 0 \
    --continue_epoch 0 \
    --lr 3e-4 \
    --setting 13_withheld \
    --root_dir $PROJECT_ROOT/$DATASET \
    --logdir $LOGDIR \
    --cpu_cores $OMP_NUM_THREADS \
    --num_repetitions 1 \
    --use_cosine_schedule 1 \
    --cosine_t0 1 \
    --validation \
    --image_architecture regnety_032 \
    --lidar_architecture regnety_032 \
    $LOAD_ARGS
