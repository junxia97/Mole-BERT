#!/bin/bash
#SBATCH --job-name=fine_tune
#SBATCH --partition=h100              # <-- from sinfo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=2:00:00
#SBATCH --account=TG-CIS230410        # <-- your allocation from submit banner
#SBATCH --chdir=/work2/10797/yiyisuperyi/stampede3/Mole-BERT
#SBATCH --output=logs/finetune_%j.out
#SBATCH --error=logs/finetune_%j.err


# Env
export CONDA_SOLVER=classic   # optional, avoids libmamba solver init error
eval "$(/work2/10797/yiyisuperyi/miniconda3/bin/conda shell.bash hook)"
conda activate gpu310
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}

echo "== Run info =="; date; hostname; pwd
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
nvidia-smi || true

python - <<'PYINFO'
import torch
print("PyTorch:", torch.__version__)
print("PyTorch compiled CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU 0:", torch.cuda.get_device_name(0))
PYINFO

srun python finetune_ori.py --input_model_file Mole-BERT --filename toxcast --dataset toxcast
