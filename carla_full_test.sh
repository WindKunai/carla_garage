#!/bin/bash
#SBATCH --account=share-ie-idi
#SBATCH --partition=GPUQ
#SBATCH --constraint="a100"
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=carla_full_%j.log

CARLA=/cluster/home/mathiels/av-sim/carla/CARLA_0.9.15
PORT=$((20000 + SLURM_JOB_ID % 10000))

echo "=== node ==="; hostname; nvidia-smi | head -n 12

module purge
module load Anaconda3/2024.02-1
module load libjpeg-turbo/2.1.5.1-GCCcore-12.3.0
source $(conda info --base)/etc/profile.d/conda.sh
conda activate lb2

cat > /tmp/carla_check_$SLURM_JOB_ID.py <<'PYEOF'
import carla, sys, time
port = int(sys.argv[1])
c = carla.Client('localhost', port); c.set_timeout(30)
print("server:", c.get_server_version(), "client:", c.get_client_version())
w = c.get_world()
print("map:", w.get_map().name)
lib = w.get_blueprint_library()
pts = w.get_map().get_spawn_points()
car = w.spawn_actor(lib.filter('vehicle.*')[0], pts[0])
print("vehicle spawned")
bp = lib.find('sensor.camera.rgb')
bp.set_attribute('image_size_x', '640'); bp.set_attribute('image_size_y', '360')
cam = w.spawn_actor(bp, carla.Transform(carla.Location(z=2)), attach_to=car)
got = []
cam.listen(lambda img: got.append(img.frame))
time.sleep(5)
print("camera frames received:", len(got))
cam.destroy(); car.destroy()
PYEOF

echo "=== attempt 1: plain vulkan ==="
cd $CARLA
./CarlaUE4.sh -vulkan -RenderOffScreen -nosound -carla-rpc-port=$PORT -graphicsadapter=0 -log -stdout -FullStdOutLogOutput > ~/carla_run1_$SLURM_JOB_ID.log 2>&1 &
CPID=$!
sleep 60
if ss -tln | grep -q ":$PORT"; then
    echo "port $PORT is listening"
    python /tmp/carla_check_$SLURM_JOB_ID.py $PORT
else
    echo "port $PORT NOT listening, CARLA output:"
    tail -n 30 ~/carla_run1_$SLURM_JOB_ID.log
    kill $CPID 2>/dev/null

    echo "=== attempt 2: loader debug ==="
    export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
    export VK_LOADER_DEBUG=all
    timeout 60 ./CarlaUE4.sh -vulkan -RenderOffScreen -nosound -carla-rpc-port=$PORT > ~/vkdebug_$SLURM_JOB_ID.log 2>&1
    grep -i -E "error|fail|cannot|not found" ~/vkdebug_$SLURM_JOB_ID.log | head -n 40
    ls -l /dev/nvidia*
fi

pkill -f CarlaUE4 2>/dev/null
echo "=== done ==="
