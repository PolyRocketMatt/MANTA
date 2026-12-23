#!/bin/bash
#SBATCH --account=dmitry_kobak
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/data/groups/vib.ai/dmitry.kobak/mkovacic/deliverables/manta_technical_report/logs/%x-%j.out
# usage: sbatch --job-name=<name> cpu.sbatch <script.py> [args]
T=${THREADS:-$SLURM_CPUS_PER_TASK}   # THREADS: threads per worker process when the script itself runs several workers
export OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T
cd /data/groups/vib.ai/dmitry.kobak/mkovacic/projects/manta/reports/2026-12-22-manta-technical-report/scripts
PYTHONDONTWRITEBYTECODE=1 /data/groups/vib.ai/dmitry.kobak/mkovacic/.xdg_data/conda/envs/manta314/bin/python -u "$@"
