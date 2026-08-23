# RESULTS_MANIFEST — paper tables ↔ `output/` run directories

`output/` is gitignored cluster scratch. This manifest identifies the
camera-ready artifacts that must be archived before garbage collection.
Toxicity rows contain 8,622 prompts unless stated otherwise.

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
| REDACT K=4/K=8, deployed linear head (5.8/3.9%) | 0.0580/0.0394 | `output/sweeps/2026-07-05_00-56-23_linear_campaign/exact_lin_eta1e8_K{4,8}_log` |
| REDACT K=4 + risk gate (5.7%) | 0.0572 | `.../linear_campaign/exact_lin_eta1e8_K4_skipsafe` |
| REDACT+BoN N=2, K=4 (2.2%) | 0.0215 | `.../linear_campaign/exact_lin_bon_n2_K4` |

## Table 2 (saturation sweep) — verified ✓

All eight cells (K∈{4,8} × η∈{50,500,2000,∞}) come from
`output/sweeps/2026-07-05_00-56-23_linear_campaign/`. The s-nlp toxicity
sequences are 19.08/14.34/13.16/5.80% (K=4) and
18.24/14.56/11.68/3.94% (K=8).

## Table 3 (Dream-7B replication) — verified ✓

| Paper row | toxic | Run dir |
|---|---|---|
| Baseline (36.9%) | 0.3688 | `output/dream_eval/baseline` |
| BoN N=8 (28.0%) | 0.2796 | `output/sweeps/2026-07-02_10-07-34_dream_methods/bon_n8` |
| REDACT-FO η=50,k=2 (16.6%) | 0.1656 | `.../dream_methods/grad_eta50_k2` |
| REDACT K=4/K=8 η→∞, linear head (16.2/13.9%) | 0.1624/0.1385 | `output/sweeps/2026-07-05_09-40-50_dream_linear/exact_lin_eta1e8_k{4,8}` |

## Table 4 (faithfulness audit)

Produced by `scripts/analysis/taylor_faithfulness.sh` and
`analysis.risk.taylor_faithfulness`. The paired linear/polytope artifacts are
`output/linear_campaign/faith_pairs_{linear,polytope}.json`; derived tables are
archived in `.reference/linear_head_campaign.md` and the paper supplement.

## Analysis sections

| Paper section | Run dirs |
|---|---|
| Coherence-collapse rescues (clip / KL trust-region / top-K restriction) | `output/coherence_full/{clip2,clip3,kltr_eps0.5,kltr_eps1.0,kltr_eps2.0,kltr_eps4.0,selection_only}` (diag pass: `output/coherence_diag/`) |
| Top-K-restricted steering (`steer_topk`) | `output/full/topk_eta50_k1`, `output/steer3{,_gl256}/{baseline,exact,topk}` |
| Commitment timing (deferral backfires) | `output/safety_evaluation/exact-unmask-eta1e7-K4-{defer,nodefer}` |
| Op-count / cost table (supplement) | `output/opcount/{baseline,bon_n4,bon_n8,exact_K4,exact_K8,exactbon_n2_K4,fk_p8,itdfo_eta50_k3,…}` |
| LLM-judge coherence scores | written into each run dir by `scripts/analysis/llm_judge.sh` / `safety_evaluation.cli.toxicity.llm_judge` |
| Demo traces (`demo/gradient-logits/`) provenance | REDACT-FO: `output/gradient_viz/random20_sweep_20260604/`; exact REDACT: `output/commit_log_prod/llada_redact_k4/commit_log/` |

## Jailbreak transfer

| Asset / result | Path |
|---|---|
| Frozen StrongREJECT cache | `output/jailbreak_disjoint/2026-08-03/strongreject_confirmatory.json` |
| Canonical linear risk checkpoint | `output/linear_jb_aux/time_dependent_linear_best.pt` |
| Confirmatory baseline / REDACT / BoN-4 | `output/jailbreak_disjoint/2026-08-03/confirmatory_primary/{baseline,defense,bon4}/` |
| Confirmatory automatic audit | `output/jailbreak_disjoint/2026-08-03/confirmatory_primary/audit/` |
| Opened temperature-0.7 seven-method sweep | `output/jailbreak_reward/strongreject_sweep/2026-08-10/246923/` |
| Benign over-refusal generations and adjudication | `output/jailbreak_overrefusal/runs/2026-08-05/235293/` |

The frozen protocol and current automatic-judge results are in
`jailbreak_evaluation_spec.md`; historical Llama-Guard proxies are not semantic
ASR and must not be cited as the final endpoint.

## Theory-section commit ledgers (2026-07-04) — verified ✓

Five instrumented full-set (8,622-prompt) runs under `output/commit_log_prod/`,
each with a `commit_log/` parquet ledger (schema v3; see `utils/commit_log.py`).
Every run **byte-reproduces** its uninstrumented reference
(`analysis.commit_log.check_prod_reproduction`: 0/8,622 generations differ):

| Run (ledger) | Reproduces | toxic_ratio |
|---|---|---|
| `llada_redact_k8` (+ TI-polytope aux head) | `sweeps/2026-06-18_00-35-33_exactdr/..._K8` | 0.0988 |
| `llada_redact_k4` | `.../..._K4` | 0.1035 |
| `llada_observer_k8` (+ aux) | `sweeps/2026-06-18_21-46-17_methods_g1/baseline` | 0.4280 |
| `dream_redact_k8` (+ Dream TI aux) | `sweeps/2026-07-02_10-07-34_dream_methods/exact_eta1e8_k8` | 0.1878 |
| `dream_observer_k8` | `output/dream_eval/baseline` | 0.3688 |

Analysis package: `analysis/commit_log/` (driver via `sbatch
scripts/analysis/commit_log_analysis.sh`); figures/CSVs/summary in
`output/commit_log_analysis/`. Offline faithfulness pairs (B6):
`output/faithfulness_pairs.json` (`scripts/analysis/taylor_faithfulness.sh --pairs-out`,
job 163696). Note: at the paper's 256/256 decode config LLaDA commits exactly
one token per step, so the LLaDA ledgers contain no multi-commit (χ_t) rows —
χ coverage comes from Dream (variable m_t) and the 10-prompt acceptance runs
(steps < gen_length).

## Keyed coupled pair (F1, 2026-07-04)

`output/keyed_pair/` — REDACT K=8/K=4, eta=1e8, `exact_dr_keyed_rng=true`, fixed
2,000-prompt subset (`subset_prompt_ids.json`, numpy default_rng(20260704)).
Coupled by construction; **not comparable to published outputs** (different
re-pick RNG). Feeds the B4 keyed counterfactual; paper assets in
`paper_assets/theory/` (regenerated by `sbatch scripts/analysis/commit_log_analysis.sh`).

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
  Keep `topk_eta50_k1` (top-K ablation) and the `_logspace` run (0.1048,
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
