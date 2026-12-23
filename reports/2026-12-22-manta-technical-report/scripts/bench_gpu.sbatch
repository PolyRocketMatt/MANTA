#!/bin/bash
#SBATCH --job-name=manta-doc-85a6-gpu
#SBATCH --account=dmitry_kobak
#SBATCH --partition=gpu_b300_96C_192T_3TB
#SBATCH --gres=gpu:b300:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=/data/groups/vib.ai/dmitry.kobak/mkovacic/deliverables/manta_technical_report/logs/%x-%j.out
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd /data/groups/vib.ai/dmitry.kobak/mkovacic/projects/manta/reports/2026-12-22-manta-technical-report/scripts
for pair in "9 10" "17 18" "41 42" "46 47" "52 53" "59 60" "83 84" "78 79"; do
  /data/groups/vib.ai/dmitry.kobak/mkovacic/.xdg_data/conda/envs/manta314/bin/python -u bench.py $pair torch 3
done
