#!/bin/bash
#SBATCH --job-name=manta-doc-85a6-bench
#SBATCH --account=dmitry_kobak
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-7%4
#SBATCH --output=/data/groups/vib.ai/dmitry.kobak/mkovacic/deliverables/manta_technical_report/logs/%x-%A_%a.out
PAIRS=("9 10" "17 18" "41 42" "46 47" "52 53" "59 60" "83 84" "78 79")
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
cd /data/groups/vib.ai/dmitry.kobak/mkovacic/projects/manta/reports/2026-12-22-manta-technical-report/scripts
/data/groups/vib.ai/dmitry.kobak/mkovacic/.xdg_data/conda/envs/manta314/bin/python -u bench.py ${PAIRS[$SLURM_ARRAY_TASK_ID]} numpy 3
