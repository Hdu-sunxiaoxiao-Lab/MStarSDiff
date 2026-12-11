# Get the absolute path of the script directory automatically
# If it does not work, specify ProjDir manually
ProjDir="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
echo "Project directory: $ProjDir"

# 设置PYTHONPATH确保Python能找到stdiff模块
export PYTHONPATH="$ProjDir:$PYTHONPATH"
CUDA_VISIBLE_DEVICES=0 accelerate launch --config_file $ProjDir/stdiff/configs/accelerate_config.yaml --num_processes 1 --main_process_port 29581 $ProjDir/stdiff/train_stdiff.py --train_config ./configs/mp4_train_config.yaml