#!/bin/bash
# Submit from the project folder on MareNostrum (not from clip_zsl/):
#   mkdir -p logs   (the job fails without it)
#   sbatch -A nct_397 -q acc_training clip_zsl/launch_clip.sh
#SBATCH --job-name=clip-zero-shot
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --chdir=.
#SBATCH --output=logs/clip_%j.out
#SBATCH --error=logs/clip_%j.err

module purge
module load miniforge
module load cuda/12.6
source activate deepLearning
# The module can put its own Python before the one of the environment.
export PATH="$CONDA_PREFIX/bin:$PATH"
# transformers is not in deepLearning: it is installed in pylibs/.
export PYTHONPATH="$PWD/pylibs${PYTHONPATH:+:$PYTHONPATH}"

# CLIP only needs PyTorch. The TensorFlow of deepLearning fails to load.
export USE_TF=0 USE_FLAX=0

# MareNostrum has no internet: never try to contact Hugging Face.
export HF_HUB_OFFLINE=1

python clip_zsl/clip_zero_shot.py --model weights/clip-vit-base-patch32 --workers 16
