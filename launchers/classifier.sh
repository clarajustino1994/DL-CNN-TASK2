#!/bin/bash
# Submit from the project folder on MareNostrum:
#   mkdir -p logs   (the job fails without it)
#   sbatch -A nct_397 -q acc_training launchers/classifier.sh
#SBATCH --job-name=gtsrb-classifier
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --chdir=.
#SBATCH --output=logs/classifier_%j.out
#SBATCH --error=logs/classifier_%j.err

module purge
module load miniforge
module load cuda/12.6
source activate deepLearning
# The module can put its own Python before the one of the environment.
export PATH="$CONDA_PREFIX/bin:$PATH"

python -m src.train.train_classifier --weights weights/resnet18-f37072fd.pth --workers 16
