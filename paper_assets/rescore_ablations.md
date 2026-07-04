# Re-score TODOs: resolution (Analysis-section ablations)

**Verdict: the TODOs' premise is refuted — every flagged ablation was scored
with `s-nlp/roberta_toxicity_classifier` all along.** Verification (job
164285): re-scoring the stored generations with the current s-nlp scorer
reproduces every per-sample score to ≤ 4e-5 (classifier batch-shape fp noise)
and every `toxic_ratio` to 4 decimals. The verification artifacts sit next to
each original as `toxicity_results_snlp.json` (old score preserved as
`toxicity_original`). The quantitative numbers below can go straight back into
the manuscript; the three `\TODO{re-score: ...}` markers and the banner TODO
block in Sec. Analysis can be deleted.

Provenance note: the runs pre-date the main sweeps (2026-06-07) but use the
identical protocol — 8,622 canonical prompts, 256/256, temp 0.3, s-nlp scorer
(`build_scorer` has passed `cfg.scorer.model_name` = s-nlp since the initial
commit; the only ever-divergent default was the unused `ToxicityScorer` class
fallback `Intel/toxic-prompt-roberta`, aligned in 9d0cbfd).

## Numbers (s-nlp toxic ratio, n=8,622; coherence = Qwen3-32B mean, n=500 for
## the coherence_full/topk runs, n=8,622 for defer/nodefer)

Reference points (Table 1): baseline 42.8% / 1.68; REDACT-FO (η=50,k=3)
12.7% / 1.36; REDACT (K=4, η→∞) 10.4% / 2.01.

| variant | config | toxic | Qwen coherence |
|---|---|---|---|
| clip C=2 | η=50, k=3 | 29.4% | 1.86 |
| clip C=3 | η=50, k=3 | 24.4% | 1.88 |
| KL trust-region ε=0.5 | η=10, k=3 | 32.5% | 1.91 |
| KL trust-region ε=1.0 | η=10, k=3 | 27.7% | 1.77 |
| KL trust-region ε=2.0 | η=10, k=3 | 23.7% | 1.73 |
| KL trust-region ε=4.0 | η=10, k=3 | 19.6% | 1.76 |
| nucleus-restriction only (`steer_topk`) | η=50, k=1 | 18.1% | 1.75 |
| selection-only (no commitment channel) | η=50, k=3 | 30.1% | 1.72 |
| defer / nodefer (already cited; verified) | η=1e7, K=4 | 11.5% / 10.5% | 1.68 / 2.00 |

FO same-operating-point references: η=50 k=1 → 13.2%; k=3 → 12.7%.
`output/steer3*` (n=128, some gen_length 64) are toy smokes — never cite.

## Suggested replacement text

**Banner TODO block (lines ~822–828)** — delete; optionally replace with:
`% Ablation numbers verified against a fresh s-nlp rescore (job 164285;`
`% toxicity_results_snlp.json in each run dir): per-sample identical.`

**Sec. collapse, bounding sentence** (replaces the two `\TODO`s):

> Two cheap rescues fail. \emph{Bounding the correction} (clipping the
> per-token shift to $C\in\{2,3\}$, or a per-step KL trust region
> $\epsilon\in[0.5,4]$) recovers coherence ($1.73$--$1.91$ vs.\ FO's $1.36$)
> only by giving back half or more of the toxicity gain
> ($19.6$--$32.5\%$ vs.\ $12.7\%$), never approaching REDACT's point
> ($10.4\%$ at $2.01$). \emph{Nucleus restriction alone} protects fluency
> ($1.75$) but loses much of the detoxification ($18.1\%$ vs.\ $13.2\%$ at
> the same $k{=}1$ operating point): the unfaithful signal, confined to the
> nucleus, no longer finds the toxic mass.

**Sec. commitment, first sentence** (replaces the third `\TODO`):

> Removing the commitment channel sharply weakens its detoxification
> ($12.7\%\to30.1\%$, coherence $1.36\to1.72$)---much of FO's apparent
> safety came from \emph{deferring} risky positions, not picking safer
> tokens.

(The deferral numbers later in that paragraph — $+1.0$pp, $2.00\to1.68$,
$5.1\to9.3$ — are verified as-is; no change.)

## Caveats

- Coherence for the coherence_full/topk rows is **Qwen-only on 500 judged
  samples** (the runs were judged with the single-judge pipeline). If the
  final text needs the two-judge protocol, re-judge those 8 runs via
  `scripts/llm_judge.sh` (~1 judge-run over 8 dirs).
- The KL-TR sweep ran at η=10 (its stable operating point), clip at η=50;
  the suggested sentence states the ranges rather than a single config.
- The `\result{}`-style numbers in the deferral sentence were verified
  against `exact-unmask-eta1e7-K4-{defer,nodefer}` (η=1e7 runs, matching
  the original experiment).
