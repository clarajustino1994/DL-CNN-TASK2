#!/bin/bash
# Submit from the project folder on MareNostrum:
#   sbatch -A nct_397 -q acc_training launchers/autoencoder.sh
#SBATCH --job-name=gtsrb-autoencoder
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --chdir=.
#SBATCH --output=autoencoder_%j.out
#SBATCH --error=autoencoder_%j.err

module purge
module load miniforge
module load cuda/12.6
source activate deepLearning

python -m src.train.train_autoencoder --workers 16
python -m src.evaluation.evaluate_ood --scores-dir outputs/autoencoder --score recon_error
