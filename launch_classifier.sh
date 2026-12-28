

module purge
module load miniforge
module load cuda/12.6
source activate deepLearning

python train_classifier.py --weights weights/resnet18-f37072fd.pth --workers 16
