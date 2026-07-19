# Bundle Audit + Generator Repoint

Last updated: 2026-07-07 (Asia/Taipei). Companion to
`linear_head_closeout.md`. Zero GPU; no generation; no config changes.

## Task 1 — Pre-registration evidence in the anonymized bundle

**Anomaly (flagged first): `linear_head_validation_spec.md` did not exist
anywhere in the repository** — the registration was issued as a written
directive on 2026-07-05 but never materialized as a file. Fabricating a
back-dated file was not an option; the honest construction shipped instead:

- **(a) Spec**: `.reference/linear_head_validation_spec.md` created,
  reproducing the three registration directives verbatim (campaign tiers +
  kill switches + predictions; harvest T1–T6 with the registered D>0
  prediction; closeout eps branches), plus the mid-campaign user-directed
  amendments (bon n3/n4 cut, Dream reduction, added observer). A provenance
  header states explicitly that the file was materialized on 2026-07-07 and
  that its mtime does NOT evidence registration time. Scrubbed copy included
  in the bundle under `reports/`.
- **(b) Timing evidence**: file mtimes are NOT usable as registration
  evidence (spec materialized post-hoc; git-archived files carry commit
  mtimes; scrubbing rewrites mtimes — reports are re-stamped via
  `touch -r`, but that preserves working-tree time, not authoring time).
  Per the task's fallback this is stated in
  `reports/README_provenance.md` inside the bundle. The *verifiable* chain
  is `reports/job_provenance.csv` — scheduler-recorded Submit/Start/End for
  all 47 session jobs (164403–165201): Tier-0 kill-switch runs
  (164632/164633, submitted 2026-07-04T23:27) and the 0b audit (164635)
  finish before the Tier-1 sweep is submitted (164711, 2026-07-05T00:56);
  Tier-2 (164944/164994) follows the second-seed acceptance; the spec's
  gate structure is checkable against this chronology.
- **(c) Reports**: `linear_head_campaign.md`, `linear_head_harvest.md`,
  `linear_head_closeout.md` added under `reports/` (scrubbed,
  mtime-preserved through scrubbing).

**Rebuilt bundle**: `output/anon_release/itd-md-anon.tar.gz` — **183 files
(was 177; +spec, +3 reports, +job_provenance.csv, +README_provenance.md),
2.24 MB**, identifying-string scan 0 files, manifest refreshed
(`output/anon_release/manifest.txt`). Not uploaded.

## Task 2 — Generator repointed at the same-state faithfulness audit

- Canonical `output/commit_log_analysis/b6_faithfulness_summary.csv`
  replaced with the patched same-state audit summary (job 164635, both
  heads on identical (state, position, candidate) triples; polytope side);
  the pre-patch file preserved as
  `b6_faithfulness_summary_prepatch164236.csv`.
- `theory_numbers.tex` + `theory_numbers_paper.tex` regenerated (job tag
  `165204-repoint(same-state faith: job 164635)`), linear block
  re-appended; `build()`/`build_linear()` report **zero missing**.
- **Emitted values equal the manual overrides**:
  `\thNumFOHitRate` = `$16.5\%$`, `\thNumFORegret` = `$0.46$` (and
  `\thFaithArgminHitRate` 0.165 / `\thFaithInversionRate` 0.175 /
  `\thFaithRegretMean` 0.458 with CIs, n=97/284).
- **All three ADDITION macros are now generator-emitted** (preferred
  branch), each with source-CSV + job provenance comments:
  `\thNumFOInversion` = `$17.5\%$` (same-state audit — note this replaces
  the pre-patch 13.0% wherever the display file carried it),
  `\thNumSwapDisagree` = `$53.6\%$` (deployed polytope-vs-linear pair, T2,
  `t2_summary.csv`), `\thNumSwapSevMedian` = `$0.91$` (severity q50 in
  polytope units, `t2_severity.csv`). Bonus: `\thNumEscapeRate` (`0.6\%`)
  and `\thNumEscapeGap` (`1.25`) are now also emitted, clearing the two
  remaining macro-lint warnings.
- **`theory_numbers_display.tex` is not in this repository** (the complete
  paper tree hasn't been synced here). Repo-side grep for `renewcommand`
  finds only the two formatting commands in `ReproducibilityChecklist.tex`
  — zero override renewcommands here. **Patch to apply in your paper tree**:
  delete the two `\renewcommand{\thNumFOHitRate}` /
  `\renewcommand{\thNumFORegret}` lines and their override comment block;
  the three ADDITION macros (`\thNumFOInversion`, `\thNumSwapDisagree`,
  `\thNumSwapSevMedian`) can be deleted from the display file as well —
  they now come from the generated `theory_numbers_paper.tex` with
  identical formatting (verify `\thNumFOInversion` usage sites expect the
  patched 17.5%, not 13.0%).
- **Verification**: `grep renewcommand` in repo tex → 0 override hits; no
  LaTeX toolchain exists on this node (`pdflatex`/`latexmk`/`tectonic`
  absent), so instead of a compile the macro lint
  (`scripts/code/test_commit_log_analysis.py`, which cross-checks every
  macro usage in paper.tex + supplementary against the generated set and
  $-nesting per context) was run: **ANALYSIS TESTS: all OK** (was failing
  on 4 macros before the repoint). A full compile check remains to be done
  once in the complete paper tree.

## Artifact state

Updated (uncommitted): `analysis/commit_log/paper_assets.py` (linear source
kind + 5 new emitted macros), `paper_assets/theory/{theory_numbers.tex,
theory_numbers_paper.tex, NUMBERS.md}`, canonical b6 faithfulness CSV
(+ prepatch backup), `.reference/linear_head_validation_spec.md`,
`output/anon_release/*` (rebuilt), `output/linear_campaign/job_provenance.csv`.
