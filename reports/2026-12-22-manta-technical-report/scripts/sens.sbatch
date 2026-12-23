#!/bin/bash
#SBATCH --account=dmitry_kobak
#SBATCH --partition=cpu_vibai
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/data/groups/vib.ai/dmitry.kobak/mkovacic/deliverables/manta_technical_report/logs/%x-%A_%a.out
# usage: sbatch --array=0-<n-1> --job-name=<name> sens.sbatch <script.py>     (task index and count are appended)
export OMP_NUM_THREADS=${THREADS:-3} OPENBLAS_NUM_THREADS=${THREADS:-3} MKL_NUM_THREADS=${THREADS:-3}
cd /data/groups/vib.ai/dmitry.kobak/mkovacic/projects/manta/reports/2026-12-22-manta-technical-report/scripts
PYTHONDONTWRITEBYTECODE=1 /data/groups/vib.ai/dmitry.kobak/mkovacic/.xdg_data/conda/envs/manta314/bin/python -u "$@" $SLURM_ARRAY_TASK_ID $SLURM_ARRAY_TASK_COUNT
