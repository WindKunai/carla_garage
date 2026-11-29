#!/bin/bash
# Local (non-SLURM) training launcher for temporal_garage on the RTX 5090 workstation.
#
# Adapted from shell_train.sh (predecessor's SLURM job). Differences:
#  - uses conda env garage_2 (torch 2.11+cu128), NOT the HPC "lb2" env
#  - CARLA python API from the local CARLA install (for the `carla` module)
#  - --root_dir points at a *clean copy* of the dataset that contains only
#    scenario subdirs (the raw data/ dir also has lb1_split, noScenarios,
#    50x36_Town13, 50x38_Town12 which break/interfere with the scan)
#  - batch size 16 to make use of the 32 GiB 5090 (was 8 on 2x A100)
#
# Usage:
#   1) prepare clean dataset root (once):
#        D=~/Documents/AD/training/carla_garage/data
#        R=~/Documents/AD/training/carla_garage/data_train
#        mkdir -p $R
#        for s in $D/*/; do
#          b=$(basename $s)
#          case $b in lb1_split|50x36_Town13|50x38_Town12) continue;; esac
#          ln -sfn $s $R/$b
#        done
#   2) run this script (add EPOCHS/BATCH to override defaults):

export PYTHONPATH="${HOME}/Documents/AD/training/carla_garage/carla/PythonAPI/carla:${PYTHONPATH}"

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0

# Kernel module is 595.91.07 but userspace libnvidia-ml is 595.99 -> plain nvidia-smi/NVML
# fails ("Driver/library version mismatch") and NCCL aborts on init. LD_PRELOAD the
# matching 595.91.07 copy from the flatpak runtime. Proper fix needs a re-login/reboot
# to reload the driver module: sudo modprobe -r nvidia_uvm nvidia_drm nvidia_modeset nvidia && sudo modprobe nvidia
NVML_FLATPAK=$(find /var/lib/flatpak/runtime -path "*GL.nvidia*" -name "libnvidia-ml.so.1" 2>/dev/null | grep -v GL32 | head -1)
export LD_PRELOAD="$NVML_FLATPAK"
if [ -z "$LD_PRELOAD" ]; then echo "WARN: no flatpak libnvidia-ml 595.91 found, NVML/NVML will be broken"; fi

EPOCHS=${EPOCHS:-31}
BATCH_SIZE=${BATCH_SIZE:-16}
EXP_ID=${EXP_ID:-tfpp_local_$(date +%m%d_%H%M)}

cd "$(dirname "$0")"
LOGDIR=${LOGDIR:-$HOME/Documents/AD/training/temporal_garage_runs}
mkdir -p "$LOGDIR"

~/miniconda3/envs/garage_2/bin/torchrun --nnodes=1 --nproc_per_node=1 --max_restarts=0 \
    --rdzv_id=1104 --rdzv_backend=c10d \
    train.py --id "$EXP_ID" \
    --use_disk_cache 1 \
    --crop_image 1 \
    --seed 0 \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --seq_len 1 \
    --seq_step 1 \
    --use_temporal_fusion 0 \
    --use_recurrent_training 0 \
    --temporal_fusion_layers 4 \
    --use_trajectory_prediction 0 \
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
    --lidar_seq_len 1 \
    --lidar_step_size 1 \
    --continue_epoch 0 \
    --lr 3e-4 \
    --setting 13_withheld \
    --root_dir "$HOME/Documents/AD/training/carla_garage/data_train" \
    --logdir "$LOGDIR" \
    --cpu_cores "$OMP_NUM_THREADS" \
    --num_repetitions 1 \
    --use_cosine_schedule 1 \
    --cosine_t0 1 \
    --image_architecture regnety_032 \
    --lidar_architecture regnety_032 \
    # --load_file <path to pretrained model_0030_0.pth> to resume/fine-tune
