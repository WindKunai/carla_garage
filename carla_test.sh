#!/bin/bash
#SBATCH --account=share-ie-idi
#SBATCH --partition=GPUQ
#SBATCH --constraint="v100|a100"
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --output=carla_test_%j.log

hostname
nvidia-smi | head -n 12
cd /cluster/home/mathiels/av-sim/carla/CARLA_0.9.15
timeout 90 ./CarlaUE4.sh -vulkan -RenderOffScreen -nosound -carla-rpc-port=2000 -graphicsadapter=0 -log -stdout -FullStdOutLogOutput
echo "exit code: $?"
