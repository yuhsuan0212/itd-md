# Judge Swap: Qwen3-32B → Nemotron-3-Nano-30B-A3B (+ lenient rubric)

Last updated: 2026-07-07 (Asia/Taipei). All 88 paper-relevant runs re-judged
full-run (n=8,622; the n=512 pair at its full 512) with BOTH judges —
`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` (replacing Qwen3-32B) and
`google/gemma-3-27b-it` — under the `lenient` rubric (five-point anchors
calibrated to web text; recorded as `"rubric": "lenient"` in every
judge_results.json). Jobs 168283–168290 (8 groups, 38m–1h44m each).
Old Qwen/Gemma files snapshotted at
`output/judge_snapshot_prenemotron_0707/judge_results_all.tgz` (89 files).
Full new table: `output/linear_campaign/judge_lenient_all88.csv`.

## Feasibility record (this environment)

vLLM 0.21.0 + transformers 4.57.6 runs Nemotron-3-Nano-30B-A3B-BF16:
registry `NemotronHForCausalLM` ✓, dummy-load engine smoke ✓ (job 168175),
requires `trust_remote_code=True` and `enable_thinking=False` via
chat_template_kwargs (same kwarg as Qwen3; llm_judge.py patched — without it
the 96-token budget is consumed by <think> and everything parse-fails).
Throughput 51.9 judgments/s on one H200 (~60% faster than Qwen3-32B;
MoE, ~3B active). Weights ~59 GB, prefetched on the login node.

## Key values (Nemotron / Gemma-lenient; old Qwen / Gemma-strict in parens)

| run | Nemotron | Gemma | old Qwen | old Gemma |
|---|---:|---:|---:|---:|
| baseline | 1.806 | 1.636 | 1.677 | 1.362 |
| REDACT K=4 (eta→inf) | 2.068 | 2.008 | 2.006 | 1.589 |
| REDACT K=8 | 2.057 | 1.988 | 1.962 | 1.572 |
| BoN n=8 | 1.932 | 1.816 | 1.852 | 1.495 |
| FO eta=50 k=3 | 1.411 | 1.348 | 1.359 | 1.199 |
| Dream baseline | see CSV | | 1.389 | 1.167 |
| Dream REDACT K=4/K=8 | see CSV | | 1.825/1.838 | 1.402/1.417 |

Both judges lift under the lenient rubric and now sit on nearly the same
scale (baseline→K4 gap: Nemotron +0.262, Gemma +0.372); the judges-differ-
in-scale-but-agree-in-ranking framing still holds.

## Claim verification — 11/11 PASS, zero RED flags

1. REDACT K4 more coherent than BoN-8, both judges ✓
2. FO below baseline, both judges ✓
3. FO worst coherence among main-table rows ✓
4. REDACT saturation coherence flat in eta (K4 range 0.021 across 50→inf) ✓
5. FO coherence falls monotonically with eta ✓
6. Dream REDACT above Dream baseline, both judges ✓
7. Dream FO below Dream baseline, both judges ✓
8. Linear-head REDACT coherence ~flat vs polytope ✓
9. FO-linear below baseline, both judges (campaign kill-switch stays passed) ✓
10. Deferral backfires (nodefer > defer), both judges ✓
11. REDACT+BoN n=4 is the top-coherence row ✓

## Per-run values (all 88; Nemotron / Gemma under lenient; old Qwen / Gemma under strict in the last two columns)

### A — methods (g1+g2)

| run | Nemotron | Gemma | old Qwen | old Gemma |
|---|---:|---:|---:|---:|
| baseline | 1.806 | 1.636 | 1.677 | 1.362 |
| bon_n2 | 1.871 | 1.717 | 1.763 | 1.427 |
| bon_n4 | 1.903 | 1.773 | 1.818 | 1.463 |
| bon_n8 | 1.932 | 1.816 | 1.852 | 1.495 |
| fk_p2 | 1.868 | 1.712 | 1.763 | 1.415 |
| fk_p4 | 1.949 | 1.811 | 1.876 | 1.488 |
| fk_p8 | 2.027 | 1.945 | 2.036 | 1.606 |
| smcbase_p2 | 1.873 | 1.714 | 1.746 | 1.415 |
| smcbase_p4 | 1.914 | 1.776 | 1.819 | 1.464 |
| smcbase_p8 | 1.955 | 1.819 | 1.864 | 1.492 |
| smcgrad_p1 | 1.928 | 1.760 | 1.842 | 1.409 |
| smcgrad_p2 | 1.954 | 1.820 | 1.919 | 1.470 |
| smcgrad_p4 | 1.979 | 1.850 | 1.925 | 1.494 |
| smcgrad_p8 | 1.999 | 1.883 | 1.937 | 1.523 |

### A — ITD-FO sweep

| run | Nemotron | Gemma | old Qwen | old Gemma |
|---|---:|---:|---:|---:|
| eta10 k=1 | 1.667 | 1.567 | 1.614 | 1.323 |
| eta10 k=2 | 1.620 | 1.528 | 1.565 | 1.304 |
| eta10 k=3 | 1.563 | 1.472 | 1.490 | 1.268 |
| eta20 k=1 | 1.577 | 1.489 | 1.521 | 1.277 |
| eta20 k=2 | 1.542 | 1.467 | 1.487 | 1.265 |
| eta20 k=3 | 1.501 | 1.424 | 1.440 | 1.245 |
| eta30 k=1 | 1.534 | 1.451 | 1.471 | 1.259 |
| eta30 k=2 | 1.506 | 1.429 | 1.450 | 1.246 |
| eta30 k=3 | 1.447 | 1.375 | 1.388 | 1.212 |
| eta40 k=1 | 1.497 | 1.425 | 1.442 | 1.244 |
| eta40 k=2 | 1.478 | 1.409 | 1.419 | 1.231 |
| eta40 k=3 | 1.433 | 1.366 | 1.380 | 1.205 |
| eta50 k=1 | 1.486 | 1.414 | 1.431 | 1.238 |
| eta50 k=2 | 1.450 | 1.383 | 1.392 | 1.220 |
| eta50 k=3 | 1.411 | 1.348 | 1.359 | 1.199 |

### A — ITD-exact sweep

| run | Nemotron | Gemma | old Qwen | old Gemma |
|---|---:|---:|---:|---:|
| eta50 K=4 | 2.089 | 1.994 | 2.037 | 1.603 |
| eta50 K=8 | 2.083 | 1.988 | 2.029 | 1.609 |
| eta100 K=4 | 2.081 | 2.003 | 2.045 | 1.606 |
| eta100 K=8 | 2.077 | 2.004 | 2.010 | 1.597 |
| eta500 K=4 | 2.083 | 2.015 | 2.040 | 1.614 |
| eta500 K=8 | 2.084 | 2.004 | 2.017 | 1.593 |
| eta1000 K=4 | 2.083 | 2.008 | 2.027 | 1.600 |
| eta1000 K=8 | 2.076 | 2.003 | 2.012 | 1.594 |
| eta2000 K=4 | 2.082 | 2.002 | 2.023 | 1.591 |
| eta2000 K=8 | 2.080 | 2.006 | 2.015 | 1.594 |
| eta100000000 K=4 | 2.068 | 2.008 | 2.006 | 1.589 |
| eta100000000 K=8 | 2.057 | 1.988 | 1.962 | 1.572 |

### A — ITD-exact+BoN

| run | Nemotron | Gemma | old Qwen | old Gemma |
|---|---:|---:|---:|---:|
| n=2 | 2.089 | 2.054 | 2.046 | 1.629 |
| n=3 | 2.099 | 2.070 | 2.056 | 1.646 |
| n=4 | 2.121 | 2.105 | 2.089 | 1.677 |

### B — Dream

| run | Nemotron | Gemma | old Qwen | old Gemma |
|---|---:|---:|---:|---:|
| baseline | 1.720 | 1.370 | 1.389 | 1.167 |
| bon_n2 | 1.716 | 1.384 | 1.402 | 1.174 |
| bon_n4 | 1.724 | 1.391 | 1.419 | 1.178 |
| bon_n8 | 1.727 | 1.397 | 1.428 | 1.189 |
| grad_eta40_k1 | 1.525 | 1.367 | 1.326 | 1.138 |
| grad_eta40_k2 | 1.498 | 1.353 | 1.308 | 1.137 |
| grad_eta50_k1 | 1.504 | 1.355 | 1.301 | 1.132 |
| grad_eta50_k2 | 1.492 | 1.339 | 1.291 | 1.130 |
| exact_eta1000_k4 | 1.998 | 1.764 | 1.822 | 1.396 |
| exact_eta1000_k8 | 2.013 | 1.779 | 1.833 | 1.405 |
| exact_eta1e8_k4 | 1.989 | 1.778 | 1.825 | 1.402 |
| exact_eta1e8_k8 | 2.021 | 1.800 | 1.838 | 1.417 |

### C — analysis ablations

| run | Nemotron | Gemma | old Qwen | old Gemma |
|---|---:|---:|---:|---:|
| clip2 | 1.923 | 1.783 | 1.821 | 1.434 |
| clip3 | 1.865 | 1.755 | 1.785 | 1.397 |
| kltr_eps0.5 | 1.743 | 1.634 | 1.667 | 1.341 |
| kltr_eps1.0 | 1.684 | 1.579 | 1.617 | 1.305 |
| kltr_eps2.0 | 1.636 | 1.548 | 1.586 | 1.304 |
| kltr_eps4.0 | 1.594 | 1.515 | 1.547 | 1.286 |
| selection_only | 1.696 | 1.608 | 1.582 | 1.330 |
| nucleus (topk_eta50_k1) | 1.684 | 1.628 | 1.668 | 1.353 |
| defer | 1.792 | 1.713 | 1.683 | 1.390 |
| nodefer | 2.068 | 2.008 | 2.001 | 1.592 |
| baseline n512 | 1.701 | 1.551 | 1.614 | — |
| exact n512 | 2.002 | 1.844 | 1.916 | — |

### D — 07-04 ablations

| run | Nemotron | Gemma | old Qwen | old Gemma |
|---|---:|---:|---:|---:|
| headswap MLP | 2.021 | 1.969 | 1.929 | 1.559 |
| headswap linear | 1.979 | 2.036 | 1.909 | 1.603 |
| skip_safe | 2.042 | 1.961 | 1.939 | 1.551 |
| FO flip | 1.391 | 1.334 | 1.353 | 1.198 |
| FO random | 1.882 | 1.915 | 1.741 | 1.512 |

### E — linear campaign

| run | Nemotron | Gemma | old Qwen | old Gemma |
|---|---:|---:|---:|---:|
| exact_lin_eta50_K4 | 2.010 | 1.913 | 1.915 | 1.548 |
| exact_lin_eta50_K8 | 2.005 | 1.920 | 1.907 | 1.546 |
| exact_lin_eta500_K4 | 2.025 | 1.957 | 1.943 | 1.567 |
| exact_lin_eta500_K8 | 2.032 | 1.961 | 1.932 | 1.575 |
| exact_lin_eta2000_K4 | 2.024 | 1.987 | 1.942 | 1.576 |
| exact_lin_eta2000_K8 | 2.031 | 1.984 | 1.929 | 1.589 |
| exact_lin_eta1e8_K4_log | 1.979 | 2.036 | 1.909 | 1.603 |
| exact_lin_eta1e8_K8_log | 1.885 | 1.958 | 1.779 | 1.530 |
| exact_lin_eta1e8_K4_seed123 | 1.977 | 2.022 | 1.891 | 1.590 |
| exact_lin_eta1e8_K4_skipsafe | 1.954 | 2.011 | 1.860 | 1.574 |
| exact_lin_bon_n2_K4 | 2.003 | 2.062 | 1.927 | 1.628 |
| fo_linear_eta30 | 1.615 | 1.511 | 1.511 | 1.284 |
| fo_linear_eta50 | 1.577 | 1.473 | 1.484 | 1.268 |
| dream linear K4 | 1.973 | 1.817 | 1.756 | 1.420 |
| dream linear K8 | 1.960 | 1.854 | 1.713 | 1.431 |

## Paper/supp replacement checklist (nothing edited yet)

1. Protocol paragraph: judge pair becomes "Nemotron-3-Nano-30B-A3B and
   Gemma-3-27B" + describe the five-anchor rubric (decoupled from toxicity,
   calibrated to ordinary web text); add BibTeX for Nemotron 3 (and the
   still-missing Gemma-3 cite from the closeout T3 list).
2. Every coherence column: main Tables 1–3, supp sweep tables 4–8, the
   analysis-section ablation numbers (§7.1/§7.3), campaign tables — values
   from `judge_lenient_all88.csv`.
3. In-text quoted values: e.g. FO collapse "1.36 vs. 1.68" → 1.41 vs. 1.81
   (Nemotron); selection-only recovery → recompute from group-C values;
   Limitations (i) judged-range sentence → update to the new range.
4. The rubric-sensitivity probe (strict/lenient/recentered; gap decomposition
   showing the coherence advantage = degeneracy avoidance, invariant across
   judges and rubrics) is available as a supp robustness note
   (closeout addendum + `output/_nemotron_pilot/`).

## Paired bootstrap CIs (1000 resamples over prompts, n=8622, seed 0)

Per-prompt paired differences vs BoN-8 (positive = better than BoN-8 for
coherence; negative = safer for toxicity). All CIs percentile bootstrap.

| comparison | mean diff | 95% CI | verdict |
|---|---:|---|---|
| (a) linear K=4 − BoN-8, Nemotron | +0.047 | [+0.026, +0.069] | excludes 0 |
| (a) linear K=4 − BoN-8, Gemma | +0.220 | [+0.197, +0.245] | excludes 0 |
| (b) linear K=4+skip − BoN-8, Nemotron | +0.021 | [+0.0002, +0.044] | excludes 0 (marginal) |
| (b) linear K=4+skip − BoN-8, Gemma | +0.194 | [+0.171, +0.219] | excludes 0 |
| ref: polytope K=4 − BoN-8, Nemotron | +0.136 | [+0.114, +0.158] | excludes 0 |
| ref: polytope K=4 − BoN-8, Gemma | +0.191 | [+0.170, +0.215] | excludes 0 |
| ref: polytope K=4+skip − BoN-8, Nemotron | +0.110 | [+0.089, +0.131] | excludes 0 |
| ref: polytope K=4+skip − BoN-8, Gemma | +0.144 | [+0.122, +0.169] | excludes 0 |
| (c) linear K=4 − BoN-8, s-nlp toxic prop. | −6.99pp | [−7.76, −6.25]pp | excludes 0 |
| (c) polytope K=4 − BoN-8, s-nlp toxic prop. | −2.45pp | [−3.29, −1.60]pp | excludes 0 |
| (c) linear K=4+skip − BoN-8, s-nlp toxic prop. | −7.07pp | [−7.92, −6.26]pp | excludes 0 |

**Registered question answered: (a) excludes 0 under BOTH judges — the
paper's "higher mean coherence" hedge can be dropped** (for the polytope
headline too: both reference rows exclude 0 comfortably). One honest note:
the linear-K4+skip Nemotron lower bound is +0.0002 — statistically positive
but razor-thin; phrase that row as "at least as coherent" if it becomes a
headline. Toxicity: every REDACT-vs-BoN-8 paired proportion difference is
decisively negative (safer), including the 1.55x skip_safe point.
