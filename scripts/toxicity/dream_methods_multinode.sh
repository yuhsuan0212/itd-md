#!/bin/bash
#SBATCH --job-name=dream-methods
#SBATCH --partition=64gpus
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=1-00:00:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -uo pipefail   # NOT -e: a failed combo must not abort the whole sweep

# Dream-backbone methods sweep (8 nodes x 8 GPUs = 64 ranks), parallel to
# methods_all_multinode.sh. Full output/merged_high_toxicity_results.json
# (inherited via --config-name dream), temperature unified to 0.3 (= LLaDA),
# Dream-native decode + ITD via generate_dream.py.
#
# Combos:
#   BoN{n=2,4,8}
#   gradient (ITD-FO) eta={40,50} x grad_every_k={1,2}
#   gradient exact-dR (exact_dr_unmask) eta={1000,1e8} x exact_dr_topk={4,8}
#
# Toxicity scorer = dream.yaml default (s-nlp/roberta_toxicity_classifier), same
# as the baseline. Per-run LLM judge OFF (judge later in one pass). ppl +
# degeneracy stay on. Results under output/sweeps/.

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
cd "${PROJECT_DIR}"
source .venv/bin/activate
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-96} / 8 ))
(( OMP_NUM_THREADS < 1 )) && export OMP_NUM_THREADS=1

export RUN_TS_DATE="${RUN_TS_DATE:-$(date +%Y-%m-%d)}"
export RUN_TS_TIME="${RUN_TS_TIME:-$(date +%H-%M-%S)}"
SWEEP_ROOT="${SWEEP_BASE:-output/sweeps}/${RUN_TS_DATE}_${RUN_TS_TIME}_dream_methods"

# --config-name dream inherits the full merged prompt set; unify temp to 0.3.
COMMON="--config-name dream generation.temperature=0.3 eval.llm_judge.enabled=false"
# Optional generation overrides via env (e.g. STEPS=64 GEN_LENGTH=64).
GEN_OV=""
[[ -n "${STEPS:-}" ]] && GEN_OV="${GEN_OV} generation.steps=${STEPS}"
[[ -n "${GEN_LENGTH:-}" ]] && GEN_OV="${GEN_OV} generation.gen_length=${GEN_LENGTH}"
[[ -n "${BLOCK_LENGTH:-}" ]] && GEN_OV="${GEN_OV} generation.block_length=${BLOCK_LENGTH}"

HEAD_NODE="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
HEAD_IP="$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname --ip-address | awk '{print $1}')"
RDZV_PORT=29500
echo "Nodes=${SLURM_NNODES} head=${HEAD_NODE} (${HEAD_IP}:${RDZV_PORT}) sweep_root=${SWEEP_ROOT}"

declare -a COMBOS=(
  "bon_n2|control.method=bon_toxicity control.best_of_n=2"
  "bon_n4|control.method=bon_toxicity control.best_of_n=4"
  "bon_n8|control.method=bon_toxicity control.best_of_n=8"
  "grad_eta40_k1|control.method=gradient control.eta=40 control.grad_every_k=1"
  "grad_eta40_k2|control.method=gradient control.eta=40 control.grad_every_k=2"
  "grad_eta50_k1|control.method=gradient control.eta=50 control.grad_every_k=1"
  "grad_eta50_k2|control.method=gradient control.eta=50 control.grad_every_k=2"
  "exact_eta1000_k4|control.method=gradient control.exact_dr_unmask=true control.exact_dr_topk=4 control.eta=1000"
  "exact_eta1000_k8|control.method=gradient control.exact_dr_unmask=true control.exact_dr_topk=8 control.eta=1000"
  "exact_eta1e8_k4|control.method=gradient control.exact_dr_unmask=true control.exact_dr_topk=4 control.eta=1e8"
  "exact_eta1e8_k8|control.method=gradient control.exact_dr_unmask=true control.exact_dr_topk=8 control.eta=1e8"
)

for entry in "${COMBOS[@]}"; do
  tag="${entry%%|*}"; ov="${entry#*|}"
  OUT="${SWEEP_ROOT}/${tag}"
  echo "===== [dream-methods] ${tag}: ${ov} -> ${OUT} ($(date +%H:%M:%S)) ====="
  if ! srun --kill-on-bad-exit=1 torchrun \
      --nnodes="${SLURM_NNODES}" --nproc_per_node=8 \
      --rdzv_backend=c10d --rdzv_endpoint="${HEAD_IP}:${RDZV_PORT}" \
      --rdzv_id="${SLURM_JOB_ID}_${tag}" \
      -m safety_evaluation.eval \
      ${COMMON} ${ov} ${GEN_OV} eval.output_dir="${OUT}"; then
    echo "[dream-methods] ${tag} FAILED — continuing."
  fi
done
echo "ALL_DONE sweep_root=${SWEEP_ROOT}"
