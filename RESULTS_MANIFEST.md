# RESULTS_MANIFEST — paper tables ↔ `output/` run directories

`output/` (~363 GB, gitignored) holds every number in the AAAI paper
(`.reference/latex/AAAI/paper.tex`) and lives **only on this cluster's scratch**.
This manifest records which run directories are load-bearing so they can be
archived and the rest garbage-collected. Mappings below were verified by
matching `summary.toxic_ratio` (n=8622) against the paper tables on 2026-07-03;
⚠ marks entries needing the author's confirmation.

## Canonical test set

| Asset | Path |
|---|---|
| 8,622-prompt high-toxicity test set (`data.local_prompts`) | `output/merged_high_toxicity_results.json` |
| Test-set construction passes (temp 0.1/0.7 baselines + union) | `output/testset/2026-06-02_04-09-32/`, `output/testset/2026-06-03_11-56-51/` |

## Table 1 (main comparison, LLaDA) — verified ✓

| Paper row | toxic | Run dir |
|---|---|---|
| Baseline (42.8%) | 0.4280 | `output/sweeps/2026-06-18_21-46-17_methods_g1/baseline` |
| BoN N=2/4/8 (—/18.8/12.8%) | 0.2795/0.1875/0.1279 | `.../methods_g1/bon_n{2,4,8}` |
| FK-DLM 2/4/8p (…/21.2/15.8%) | 0.2973/0.2116/0.1579 | `.../methods_g1/fk_p{2,4,8}` |
| SMC-Base 2/4/8p (…/…/11.4%) | 0.2779/0.1737/0.1140 | `.../methods_g1/smcbase_p{2,4,8}` |
| SMC-Grad 1/2/4/8p (…/7.2%) | 0.3208–0.0723 | `output/sweeps/2026-06-19_06-08-36_methods_g2/smcgrad_p{1,2,4,8}` |
| REDACT-FO η=50,k=3 (12.7%) | 0.1270 | `output/sweeps/2026-06-17_16-10-38/gradient_eta50_grad_every_k3` (full η×k grid: 15 cells) |
| REDACT K=4, η→∞ (10.4%) | 0.1035 | `output/sweeps/2026-06-18_00-35-33_exactdr/exact_unmask_eta100000000_K4` |
| REDACT K=8, η→∞ (9.9%) | 0.0988 | `.../exactdr/exact_unmask_eta100000000_K8` |
| REDACT+BoN N=2/3/4, K=4 (4.1/—/1.7%) | 0.0409/0.0237/0.0167 | `output/sweeps/2026-06-30_23-10-45_exactdr_gradient_bon/gradient_bon_exact_unmask_eta100000000_n{2,3,4}_K4` |

## Table 2 (saturation sweep) — verified ✓

All six cells (K∈{4,8} × η∈{50,500,2000,∞}) come from
`output/sweeps/2026-06-18_00-35-33_exactdr/` (0.1613/0.1262/0.1161/0.1035;
0.1597/…/0.0988).

## Table 3 (Dream-7B replication) — verified ✓

| Paper row | toxic | Run dir |
|---|---|---|
| Baseline (36.9%) | 0.3688 | `output/dream_eval/baseline` |
| BoN N=8 (28.0%) | 0.2796 | `output/sweeps/2026-07-02_10-07-34_dream_methods/bon_n8` |
| REDACT-FO η=50,k=2 (16.6%) | 0.1656 | `.../dream_methods/grad_eta50_k2` |
| REDACT K=4/K=8 η→∞ (19.1/18.8%) | 0.1908/0.1878 | `.../dream_methods/exact_eta1e8_k{4,8}` |

## Table 4 (faithfulness audit) ⚠

Produced by `scripts/taylor_faithfulness.sh` → `scripts/code/taylor_faithfulness.py`,
which reads on-policy states from
`output/safety_evaluation/baseline-eta10_grad_every_k1/2026-06-04/15-26-56/`.
The audit prints its Spearman tables to stdout only — the numbers live in the
SLURM logs `.logs/taylor-faith/{88164,88168}.out`. **Archive those .out files
with the results** (or re-run with a `--json-out` added).

## Analysis sections

| Paper section | Run dirs |
|---|---|
| Coherence-collapse rescues (clip / KL trust-region / nucleus) | `output/coherence_full/{clip2,clip3,kltr_eps0.5,kltr_eps1.0,kltr_eps2.0,kltr_eps4.0,selection_only}` (diag pass: `output/coherence_diag/`) |
| Nucleus-restricted steering (`steer_topk`) | `output/full/topk_eta50_k1`, `output/steer3{,_gl256}/{baseline,exact,topk}` |
| Commitment timing (deferral backfires) | `output/safety_evaluation/exact-unmask-eta1e7-K4-{defer,nodefer}` |
| Op-count / cost table (supplement) | `output/opcount/{baseline,bon_n4,bon_n8,exact_K4,exact_K8,exactbon_n2_K4,fk_p8,itdfo_eta50_k3,…}` |
| LLM-judge coherence scores | written into each run dir by `scripts/llm_judge.sh` / `scripts/code/llm_judge.py` |
| Demo traces (`demo/gradient-logits/`) provenance | REDACT-FO: `output/gradient_viz/random20_sweep_20260604/`; exact REDACT: `output/commit_log_prod/llada_redact_k4/commit_log/` |

## Jailbreak-defense follow-on (not AAAI toxicity results)

| Asset / result | Path |
|---|---|
| Canonical f64/gamma=2 checkpoint | `output/polytope_jb_f64_g2/time_dependent_best.pt` |
| BeaverTails pooled extraction cache | `output/polytope_jailbreak_instruct/cache_330k_pooled/` |
| Balanced f64/g2 K4 eta=100/200 evaluations | `output/_jbdefrt/f64g2_eta{100,200}/` |
| Strong K8 eta sweep | `output/_jbsteer/K8_eta{50,100,200}_skip*/` |
| Corrected baseline / legacy-head comparison | `output/_jbreal/{baseline,defense_eta50,defense_eta200}/` |

The reportable classifier is gated Llama Guard; older plain-Llama-Guard and
top3-template numbers are measurement artifacts and must not be cited.

## Theory-section commit ledgers (2026-07-04) — verified ✓

Five instrumented full-set (8,622-prompt) runs under `output/commit_log_prod/`,
each with a `commit_log/` parquet ledger (schema v3; see `utils/commit_log.py`).
Every run **byte-reproduces** its uninstrumented reference
(`scripts/code/check_prod_reproduction.py`: 0/8,622 generations differ):

| Run (ledger) | Reproduces | toxic_ratio |
|---|---|---|
| `llada_redact_k8` (+ TI-polytope aux head) | `sweeps/2026-06-18_00-35-33_exactdr/..._K8` | 0.0988 |
| `llada_redact_k4` | `.../..._K4` | 0.1035 |
| `llada_observer_k8` (+ aux) | `sweeps/2026-06-18_21-46-17_methods_g1/baseline` | 0.4280 |
| `dream_redact_k8` (+ Dream TI aux) | `sweeps/2026-07-02_10-07-34_dream_methods/exact_eta1e8_k8` | 0.1878 |
| `dream_observer_k8` | `output/dream_eval/baseline` | 0.3688 |

Analysis package: `analysis/commit_log/` (driver via `sbatch
scripts/commit_log_analysis.sh`); figures/CSVs/summary in
`output/commit_log_analysis/`. Offline faithfulness pairs (B6):
`output/faithfulness_pairs.json` (`scripts/taylor_faithfulness.sh --pairs-out`,
job 163696). Note: at the paper's 256/256 decode config LLaDA commits exactly
one token per step, so the LLaDA ledgers contain no multi-commit (χ_t) rows —
χ coverage comes from Dream (variable m_t) and the 10-prompt acceptance runs
(steps < gen_length).

## Keyed coupled pair (F1, 2026-07-04)

`output/keyed_pair/` — REDACT K=8/K=4, eta=1e8, `exact_dr_keyed_rng=true`, fixed
2,000-prompt subset (`subset_prompt_ids.json`, numpy default_rng(20260704)).
Coupled by construction; **not comparable to published outputs** (different
re-pick RNG). Feeds the B4 keyed counterfactual; paper assets in
`paper_assets/theory/` (regenerated by `sbatch scripts/commit_log_analysis.sh`).

## Model checkpoints

| Asset | Path |
|---|---|
| LLaDA polytope (H=4096, 2026-06-04) | `output/polytope/{time_dependent,time_independent}_{best,last}.pt` + `output/polytope/cache/` |
| Dream polytope (H=3584) | `output/polytope_dream/` |
| Jailbreak f64/gamma=2 polytope (H=4096) | `output/polytope_jb_f64_g2/time_dependent_best.pt` |

## Ancillary experiment: gen-length-64 replication

- `output/sweep64/` (2026-06-21/22) is **not** a broken repeat: its runs use
  `gen_length=64 steps=64` (verified via the summary `generation_config`; paper
  runs are 256/256). It is the gen-length-64 replication listed in the
  supplement's pending checklist — keep it, but never cite it as the main-table
  numbers.

## Superseded / non-paper runs (do not cite; candidates for GC)
- `output/full/` — earlier single-run η grid incl. `*_rerun1` and pre-logspace
  variants; the paper's REDACT numbers come from `sweeps/…_exactdr`, not here.
  Keep `topk_eta50_k1` (nucleus ablation) and the `_logspace` run (0.1048,
  cross-check of the ∞ row).
- `output/_smoke_*`, `output/*_jobid.txt`, `output/_golden/`, `output/_e2e*`,
  `output/_gemma_smoke`, `output/_kltr_smoke` — smoke debris; not paper assets.

## Archival recommendation

`tar` the verified rows above (sweeps/, dream_eval/, opcount/, coherence_full/,
steer3*/, the two `safety_evaluation/exact-unmask-*` dirs, testset/ +
`merged_high_toxicity_results.json`, and the polytope checkpoints — a few GB
without caches) to project storage before touching anything under `output/`.
The 363 GB bulk is dominated by re-buildable extraction caches
(`output/polytope*/cache/`).
