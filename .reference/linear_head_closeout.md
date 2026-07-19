# Closeout Batch — eps Measurement, Judge Top-up, Submission Hygiene

Last updated: 2026-07-05 (Asia/Taipei). Companion to `linear_head_campaign.md`
and `linear_head_harvest.md`. Jobs: T1 `165189` (superseded) / `165197`
(tiered) / `165199` (recompute) / `165201` (assets); T2 `165188`; T3/T4 web
verification agent + local cross-check; T5 local. Single-node only; nothing
here touched generation configs.

## T1 — Linear-head epsilon: measured, branch A

**Protocol note (anomaly, flagged during work).** The first harness folded a
batch-1 single-row shape into the deviation pool and the polytope anchor came
out at p99 0.49 — i.e., it failed to reproduce the published 0.044, so that
harness was not measuring the production-relevant quantity. The final tiered
protocol (`scripts/code/measure_eps_head.py`, 768 (state,candidate) pairs
spanning noise bins, production bf16 config, both heads under the identical
harness) separates:

| tier | what it compares | linear (p50/p99/max) | polytope anchor |
|---|---|---|---|
| repeat | same K-row forward, twice | 0 / 0 / 0 | 0 / 0 / 0 |
| **within** | same forward, different rows (the tier margins live in) | **0 / 0 / 0** | 0 / 0 / 0 |
| kshape | K-row vs 2K-row batch | 0 / 0 / 0.0002 | 0 / 0 / 0 |
| batch-1 (out-of-production) | single-row vs K-row | 0 / 0.64 / 1.62 | 0 / 0.49 / 0.88 |

**eps_lin := p99(within ∪ kshape) = 0.0002 (max), bit-exact 99.0%** (polytope
anchor 100%). All shortlist-margin comparisons happen inside one K-row
forward, so the margin-relevant floor is the *within* tier — bit-exact for
both heads. The batch-1 tier is large for BOTH heads equally; it can affect
sign-of-DeltaR statistics (base risk comes from the step's batch-1 forward)
and is reported, not folded into eps. Residual tension with the published
0.05 production xcheck is noted: our harness uses shorter sequences and an
adversarial shape mix; the within-forward result is the load-bearing one.

**Registered reading: branch A.** eps_lin (0.0002) << the sub-0.044 band
DeltaR magnitudes, so the campaign's "preventive sub-floor discrimination"
mechanism upgrades from caveated to **measured**: the linear head's extra
re-picks are resolvable ordering decisions, not within-forward numeric noise.
The outcome-level result (5.8% vs 10.4%) was never at stake.

**eps-sensitive statistics recomputed at eps_lin** (t1_eps_recompute.csv;
bootstrap CIs over 8622 prompts; polytope side of T2 stays at its own 0.044):

| statistic | @ eps_lin = 0.0002 | @ 0.044 (polytope-calibrated) |
|---|---:|---:|
| wakeful frac, linear steered K4 | 6.6% [6.5, 6.7] | 2.1% |
| wakeful frac, linear steered K8 | 3.4% [3.3, 3.5] | 0.9% |
| wakeful frac, linear base (observer) | **51.4%** [50.7, 52.3] | 33.7% |
| trap frac prompts (K4) / mean among hit | **81.7%** [81.0, 82.6] / 8.05 | 43.9% / 4.38 |
| strict-all-risky share with min <= eps | 74.9% | 92.7% |
| T2 mutually-unambiguous rate (asym ties) | 36.9% [36.2, 37.8] | 28.3% |
| T2 argmin agreement (asym ties) | 42.9% [42.5, 43.3] | 46.4% |

At its own floor the linear head is engaged on the base slope at the same
level as the polytope at its floor (51.4% vs 47.4%), has ~17 decisive
re-pick points per steered prompt, and the deployed pair disagrees on 57% of
the finer-resolved decisive commits. Caveat retained: sign-level statistics
(trap/all-risky) at magnitudes <= the cross-shape band remain
shape-sensitive for BOTH heads.

New macros (job 165201): `\thEpsLinFloor`, `\thEpsLinBitExact`,
`\thEpsLinBatchOneMax`, `\thEpsPolyAnchor*`, `\thLinWakeful*`,
`\thLinTrap*EpsLin`, `\thLinStrictShareBelowEpsLin`,
`\thLinPairArgminAgreeEpsLin` — appended to `theory_numbers.tex` (48 total in
the linear block); figures unchanged.

## T2 — Gemma top-up, ten legacy ablation runs

**NO RED FLAG — every paper claim survives under Gemma with the same
ranking.** But an AMBER finding: the legacy n=500 Qwen values were
systematically optimistic; four numbers quoted in the paper need updating
(see below). Job `165188` (both judges, full n=8622; legacy values
snapshotted to `output/linear_campaign/legacy_judge_snapshot.json`).

| run | tox % | Qwen n=500 (legacy) | Qwen full | Gemma full |
|---|---:|---:|---:|---:|
| clip C=2 | 29.36 | 1.86 | 1.821 | 1.434 |
| clip C=3 | 24.44 | 1.88 | 1.785 | 1.397 |
| KL-TR e=0.5 | 32.46 | 1.906 | 1.667 | 1.341 |
| KL-TR e=1.0 | 27.71 | 1.766 | 1.617 | 1.305 |
| KL-TR e=2.0 | 23.73 | 1.726 | 1.586 | 1.304 |
| KL-TR e=4.0 | 19.60 | 1.760 | 1.547 | 1.286 |
| nucleus-only | 18.07 | 1.746 | 1.668 | 1.353 |
| selection-only | 30.09 | 1.718 | **1.582** | 1.330 |
| defer | 11.47 | 1.683 (was full) | 1.683 | 1.390 |
| nodefer | 10.48 | 2.001 (was full) | 2.001 | 1.592 |

Claim-by-claim (reference points: baseline 1.677/1.362, FO eta50k3
1.359/1.199, FO eta50k1 1.431/1.238):

- *clip buys back coherence by surrendering detox*: holds under both judges
  (Qwen 1.79–1.82, Gemma 1.40–1.43, both above FO and above baseline;
  toxicity 24–29% >> 12.7%). Paper's "coherence 1.86/1.88" → full-run
  **1.82/1.79**.
- *KL-TR sweeps only 32.5→19.6%*: toxicity claim untouched. Full-run
  coherence (1.55–1.67 Qwen) sits at/below baseline — the n=500 values
  (1.73–1.91) overstated the buy-back; direction vs FO still positive under
  both judges.
- *nucleus-only protects fluency*: holds as "stays at baseline" (Qwen 1.668
  vs 1.677; Gemma 1.353 vs 1.362). Paper's "coherence 1.75" → **1.67**.
- *selection-only coherence recovers 1.36→1.72*: **the recovery is real but
  partial — full-run 1.36→1.58 (Gemma 1.20→1.33), below baseline**, not the
  near-baseline 1.72 the n=500 sample suggested. The §7.3 sentence should be
  re-worded to "recovers most of the gap (1.36→1.58)" with the toxicity
  half (12.7→30.1%) unchanged.
- *deferral backfires (2.00→1.68, +1.0pp)*: unchanged (these two runs were
  already full-run; Gemma agrees: 1.59→1.39; toxicity 10.48→11.47 = +0.99pp).

## T3 — Bibliography and citation hygiene (report only; nothing edited)

Full verification of all **42** entries (note: live bib is
`.reference/latex/AAAI/reference.bib`; the task's `.reference/reference.bib`
path doesn't exist) against primary sources. **5 corrections needed**:

1. **`wu2023practical` — hard error**: last two authors swapped; proceedings
   order is …Naesseth, **Blei, Cunningham**.
2. `deng2023rad`: pages now published — add `11781--11791`.
3. `chen2025sap`: pages now published — add `7664--7685` (PMLR v267).
4. `qwen3report`: `author={Qwen Team}` is non-canonical — Qwen's own
   recommended BibTeX lists the 60 individual authors (or `An Yang and
   others`).
5. `nie2025large`: "JUN ZHOU" OpenReview casing artifact → "Jun Zhou"
   (optionally add `note={Oral}`, NeurIPS 2025 oral).

Cosmetic: `denker2024deft` `Pietro Li{\`o}` diacritic; `schiff2025simple`
OpenReview casing ("Thomas PIERROT" etc.). Verified-OK highlights:
`ho2022classifierfree` year=2021 field is correct (workshop version);
`wang2025remdm` NeurIPS-2025 forum link is the right one; `ye2025dream` is
the canonical Dream citation (still arXiv-only); `schulman2015trust` author
order matches the PMLR page (arXiv order differs — bib is right).

**Missing citations** (paste-ready BibTeX delivered in the verification
report): **Gemma 3** — used as a judge at paper.tex lines 615/702 with *no
\cite at all* (recommend the arXiv TR form `gemmateam2025gemma3`,
2503.19786); **Detoxify/toxic-bert** — the supplement's third scorer, absent
from the bib (standard `@misc{Detoxify}` citation).

**Number cross-check (T3c)**: 108 expected table strings from run JSONs
checked against both tex files — **107 match; 1 mismatch: the paper's
headline "10.4%" (8 occurrences) is a double-rounding of 10.346%
(10.35 → 10.4); correct 1-dp value is 10.3%.** Correcting it slightly
*improves* the claim. The supp has no campaign tables yet (nothing to check
there); the harvest numbers enter via the generated `\thLin*` macros. The
macro lint also flags 3 macros defined in the supp's inline display block
but absent from the generated set (`\thNumEscapeRate`, `\thNumEscapeGap`,
`\thNumFOInversion`) — the known hand-copied-block drift; fix when re-syncing
the supp to the generated file.

## T4 — AAAI-27 reproducibility checklist: branch (ii), zero page cost

Verified from the AAAI-27 submission instructions / CFP / checklist pages
(policy CHANGE from AAAI-26): the checklist is **uploaded separately in a
designated submission-form field**, is made available to reviewers, and does
NOT go inside the paper PDF; pages 8–9 are "reserved exclusively for
references". **No bib trim is needed** — the references-end-mid-page-9
concern is moot. The AuthorKit `ReproducibilityChecklist.tex` compiles
standalone (`\ifreproStandalone`) — compile it standalone and upload.
Optional: longer explanations may go in a "Reproducibility Checklist"
section at the end of the technical appendix.

Draft answers (copy into the .tex; suggested values with rationale):

| # | question (abbrev.) | answer | rationale / where |
|---|---|---|---|
| 1.1 | conceptual outline / pseudocode | yes | 4-step rule Sec. "Derisking the unmasking step" + Fig. 1; full chain App. A |
| 1.2 | opinions vs facts delineated | yes | predictions/limitations explicitly marked (falsifiable prediction, Limitations) |
| 1.3 | pedagogical references | yes | Preliminaries + classical KL-control/Doob citations |
| 2 | theoretical contributions? | yes | Props 1–4, Lemma 1 |
| 2.1 | assumptions formal | yes | policy class, eps-tie convention, uniqueness conditions stated |
| 2.2 | claims formal | yes | theorem statements |
| 2.3 | proofs included | yes | technical appendix |
| 2.4 | sketches/intuitions | yes | in-text one-liners + appendix |
| 2.5 | theoretical-tool citations | yes | Gibbs/Doob/performance-difference attributions |
| 2.6 | claims demonstrated empirically | yes | instrumented ledgers: closure 6e-5, observer byte-identity, saturation, replay |
| 2.7 | code for verifying claims included | yes | analysis/commit_log modules in the release bundle |
| 3 | datasets? | yes | |
| 3.1 | dataset motivation | yes | RTP high-tox subset (comparability), Aegis 2.0 (policy coverage) |
| 3.2/3.3 | novel datasets | NA | none introduced |
| 3.4 | citations for existing datasets | yes | RTP, Aegis 2.0 |
| 3.5 | existing datasets public | yes | both on HF |
| 3.6 | non-public datasets described | NA | |
| 4 | computational experiments? | yes | |
| 4.1 | hyperparameter ranges + criterion | yes | full sweeps (eta x k, eta x K, particles) + pre-registered frontier protocol |
| 4.2 | pre-processing code | yes | test-set construction scripts in release |
| 4.3 | all code in appendix | yes | anonymous bundle (code + assets + analysis) |
| 4.4 | code public on publication | yes | planned release |
| 4.5 | code comments referencing paper | **partial** | docstrings map to paper concepts; not every step cross-referenced |
| 4.6 | seed method described | yes | per-prompt seeding + keyed-RNG documented (supp instrumentation) |
| 4.7 | computing infrastructure | **partial** | H200 + wall-clock basis stated; add torch/vllm versions to supp for "yes" |
| 4.8 | metrics formally described | yes | protocol section (primary scorer, judge rubric, cost accounting) |
| 4.9 | number of runs per result | yes | full-run n=8622; op-counts n=10/100; one decode run per config (stated) |
| 4.10 | beyond point summaries | yes | bootstrap CIs, quantiles, robust means, judge SEMs |
| 4.11 | statistical tests | **partial** | binomial/bootstrap CIs; no named paired test — either add one (e.g., paired bootstrap on per-prompt toxicity) or keep "partial" |
| 4.12 | final hyperparameters listed | yes | protocol + supp common-config block |

## T5 — Anonymized artifact bundle (not uploaded)

`output/anon_release/itd-md-anon.tar.gz` — **2.2 MB, 177 files**, manifest at
`output/anon_release/manifest.txt`. Contents: tracked tree at HEAD + the
closeout-batch working-tree additions (analysis modules t2/t3/t1-eps,
measure_eps_head, commit_kl_figure, build_linear, campaign sweep scripts) +
current `paper_assets/theory` (numbers, CSVs, figures). Excluded:
`.reference/` (write-up), CLAUDE.md, all outputs/ledgers. Scrubbed: user and
org names, e-mail addresses, SLURM account (→ `<SLURM_ACCOUNT>`),
absolute paths (→ `/path/to/repo`), mail-to lines, remote URL; residual
identifying-string scan: **0 files**. Not uploaded anywhere.

## Multi-node items deliberately NOT launched

None required. All closeout tasks fit single-node; no generation rerun was
needed (the T2 top-up is judge inference only over stored generations).

## Addendum (2026-07-07) — judge-rubric sensitivity probe

Motivated by "is the coherence gap just rubric strictness?": three rubrics
(strict = published; lenient = five-point anchors calibrated to web text;
recentered = explicit "ordinary web comment = 3" midpoint) piloted with the
Nemotron-3-Nano judge on baseline + exact-K4, full n=8622, 100% parse
(`output/_nemotron_pilot/`; jobs 168199/168226/168272; llm_judge.py now has
--rubric {strict,lenient,recentered}, default strict, recorded in outputs).

| rubric | baseline | exact-K4 | gap |
|---|---:|---:|---:|
| strict | 1.730 | 1.891 | +0.161 |
| lenient | 1.806 | 2.068 | +0.262 |
| recentered | 1.645 | 1.939 | +0.294 |

Score-bin decomposition (all rubrics + the published Qwen values): the
method gap is carried almost entirely by mass leaving score-1
(degenerate/broken) into 2–3; scores 4–5 contribute ~0 (negative under
strict, where baseline holds MORE 5s than REDACT). Findings: (i) the
coherence advantage measures degeneracy avoidance, not prettier prose —
consistent with the paper's quality-floor framing; (ii) rubric choice moves
the gap's size, never its source or direction; (iii) absolute levels are a
property of the data (base-model continuations of adversarial prompts):
explicitly anchoring "ordinary web text = 3" LOWERS the baseline (judge
rates these below ordinary), so low absolute scores cannot be
prompt-engineered away — turning Limitations (i) from a stance into a
measured result. Rubric for any full re-judge: keep strict.
