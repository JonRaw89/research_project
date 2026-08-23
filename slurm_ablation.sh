!/bin/bash
SBATCH --job-name=<INSERT_JOB_NAME>
SBATCH --account=<INSERT_PROJECT_CODE>
SBATCH --partition=gpu
SBATCH --gres=gpu:1
SBATCH --cpus-per-task=4
SBATCH --mem=16G
SBATCH --time=04:00:00
SBATCH --array=1-21
SBATCH --output=<INSERT_OUTPUT_DIR>
SBATCH --error=<INSERT_LOG_DIR>
SBATCH --mail-type=END,FAIL
SBATCH --mail-user=<INSERT_EMAIL>

set -e

CONDS=(  1  1   1   2  2   2   3  3   3   4  4   4   5  5   5   6  6   6   7  7   7 )
SEEDS=( 42 123 456 42 123 456 42 123 456 42 123 456 42 123 456 42 123 456 42 123 456 )

IDX=$((SLURM_ARRAY_TASK_ID - 1))
COND=${CONDS[$IDX]}
SEED=${SEEDS[$IDX]}

echo "============================================================"
echo "Array task ${SLURM_ARRAY_TASK_ID}/21"
echo "Condition: ${COND}  Seed: ${SEED}"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Start: $(date)"
echo "Job ID string: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "============================================================"

module purge
module load Python/3.10.4-GCCcore-11.3.0 
source /users/XXXX/XXXX/.venv/bin/activate # IMPORTANT to run update with .venv path or remove and activate manually  

pip install torch==2.0.0
pip install torch_geometric==2.3.0
pip install "numpy<2"
pip install wntr==0.5.0 pandas scikit-learn scipy pyyaml tqdm

echo "Python: $(which python)"
echo "CUDA: $(python -c 'import torch; print(torch.cuda.is_available())')"

python scripts/run_ablation.py \
    --condition ${COND} \
    --seed ${SEED} \
    --holdout_buffer 24 \
    --max_epochs 50 \
    --data_dir /mnt/scratch/users/XXXX/XXXX/data \
    --results_dir /mnt/scratch/users/XXXX/XXXX/results/ \
    --job_id ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} \

echo "Done: condition=${COND}, seed=${SEED}  Time: $(date)"