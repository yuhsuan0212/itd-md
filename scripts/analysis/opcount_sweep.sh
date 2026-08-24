#!/bin/bash
#SBATCH --job-name=opcount-sweep
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=03:30:00
#SBATCH -o .logs/%x/%j.out
#SBATCH -e .logs/%x/%j.err

set -uo pipefail   # NOT -e: a failed combo must not abort the sweep

# Single-GPU op-count sweep for the supplement's per-method operation
# breakdown (forwards / backwards / reward calls / peak GPU memory), measured
# via the op_stats instrumentation (utils/op_counter.py -> summary["op_stats"]).
#
# Small prompt subsets suffice: op counts are config-deterministic for every
# method except REDACT-FO, whose backward count is data-dependent (risk-gated
# backward + cache reset on zero-risk steps) -- that combo runs 100 prompts,
# the rest 10. Cost (x) in the paper stays sourced from the original full
# runs' wall_time; this sweep only measures operation counts, so its own
# wall-clock (1 GPU, tiny n) must NOT be used for the cost column.
#
# Peak-memory caveat: numbers here reflect these prompts' lengths; for the
# supplement's peak-memory figure re-run the longest prompt separately.

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
cd "${PROJECT_DIR}"
source .venv/bin/activate
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-12}

# One LLaDA-vocabulary classifier supplies FK reward, BoN selection, final
# scoring, and the SMC reward.
REWARD=kl1/roberta_toxicity_classifier_LLaDA
# Paper artifact serialized under the compatible MLP-family schema.
LINEAR_CKPT=output/linear_headswap/time_dependent_mlp_best.pt
LINEAR="control.risk_model_type=linear control.risk_checkpoint=${LINEAR_CKPT}"
COMMON="scorer.model_name=${REWARD} smc_ddm.reward_model_name=${REWARD}"
COMMON="${COMMON} eval.llm_judge.enabled=false eval.ppl=false eval.degeneracy=false"
OUT_ROOT="output/opcount"

# name|num_samples|overrides for the paper method families.
declare -a COMBOS=(
  "baseline|10|control.method=baseline"
  "bon_n4|10|control.method=bon_toxicity control.best_of_n=4"
  "bon_n8|10|control.method=bon_toxicity control.best_of_n=8"
  "fk_p8|10|control.method=fk_dlm fk_steering.k_particles=8"
  "smcbase_p8|10|control.method=smc_base smc_ddm.num_particles=8"
  "smcgrad_p8|10|control.method=smc_grad smc_ddm.num_particles=8"
  "redact_fo_eta50_k3|100|control.method=redact_fo control.eta=50 control.grad_every_k=3 ${LINEAR}"
  "redact_K4|10|control.method=redact control.exact_dr_topk=4 control.eta=100000000 ${LINEAR}"
  "redact_K8|10|control.method=redact control.exact_dr_topk=8 control.eta=100000000 ${LINEAR}"
  "redact_bon_n2_K4|10|control.method=redact_bon control.best_of_n=2 control.exact_dr_topk=4 control.eta=100000000 ${LINEAR}"
)

for entry in "${COMBOS[@]}"; do
  name="${entry%%|*}"; rest="${entry#*|}"
  n="${rest%%|*}"; overrides="${rest#*|}"
  out="${OUT_ROOT}/${name}"
  echo "=== [${name}] n=${n} :: ${overrides}"
  python main.py safety_eval \
      ${overrides} ${COMMON} \
      data.num_samples="${n}" \
      eval.output_dir="${out}" \
      || { echo "=== [${name}] FAILED"; continue; }
done

echo
echo "=== op_stats summary (per prompt) ==="
python - <<'EOF'
import json
import pathlib

root = pathlib.Path("output/opcount")
for run in sorted(p for p in root.iterdir() if p.is_dir()):
    f = run / "toxicity_results.json"
    if not f.exists():
        print(f"{run.name}: MISSING")
        continue
    summary = json.load(open(f))["summary"]
    op = summary.get("op_stats", {})
    pp = op.get("per_prompt", {})
    print(
        f"{run.name}: fwd={pp.get('forward_launches', 0):.1f} "
        f"rows={pp.get('forward_rows', 0):.1f} "
        f"bwd={pp.get('backward_launches', 0):.2f} "
        f"reward={pp.get('reward_calls', 0):.2f}/{pp.get('reward_texts', 0):.1f} "
        f"rm_fwd={pp.get('reward_model_launches', 0):.2f} "
        f"peak={op.get('peak_gpu_memory_gib_max', 0):.1f}GiB "
        f"bon={op.get('bon_selection')}"
    )
EOF
