# Phase 6 validation record

## Scope and provenance

Observed on Linux with CPython **3.12.16**, the runtime pins in
`requirements.txt`, pytest 8.3.5, Ruff 0.11.13, ReportLab 5.1.0 and an installed
Brave/Chromium browser driven through **chrome-devtools-axi**.

Starting `origin/main`: `0b5aa6f8f202bb3e8aebdab088d17ffdbb0e7cf2` (freshly
fetched and equal to the initial HEAD). It contained only the notebook/research
scripts, not the website. Explicit integration approval superseded the initial
documentation-only prohibition. Published implementation commits `df9e418` and
`f9dd289` were inspected and cherry-picked as `8b40ff2` and `43565c6` on exact
branch **`phase_6`**. Source work, cleaner UI, tests, data installer and historical
Phase 5 analysis/report were preserved; no scratch environment was imported.
Main was not modified. Product behavior was not redesigned or retuned.

The executable evidence below was rerun on that integrated code, not borrowed
from the stopped worker's earlier 42-test record or the historical Windows
Phase 5 report. Subsequent changes are documentation/report-generation assets.
Historical results and screenshots remain historical; generated research
outputs were compared, saved locally, and restored to the committed references.
No merge, deployment or fresh CI-green claim is made here.

## Environment and data

A pre-existing CPython 3.12 toolchain was copied read-only into this worktree's
ignored `.tools/`; `.venv/` and all dependency installs/caches were project-local.
No system packages or shared daemon settings were changed. The runtime and
`requirements-dev.txt` installed successfully; `python -m pip check` reported
**No broken requirements found**. Optional notebook packages and a fresh
Playwright-managed browser installation were not needed for these checks.

Common POSIX environment for tests/research:

```bash
source .venv/bin/activate
export MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
```

- `python scripts/setup_data.py`: downloaded the public archive and verified
  `11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be`.
- `python scripts/setup_data.py --archive .tools/scifact_data.tar.gz --destination .tools/offline-data`:
  verified the offline archive; installed corpus bytes matched the online install.
- Original notebook preprocessing cells **6, 7, 11–26, 44–47, 49** were executed
  with real raw JSONL inputs and a scratch output directory. Acquisition and
  unsafe legacy extraction cells were deliberately not executed. All six emitted
  processed CSVs matched supplied CSVs via `pandas.testing.assert_frame_equal`;
  train/dev claim IDs were disjoint. This is not a notebook Run All claim.
- App status reported **5,183 documents, 45,952 sentences, 1,312 training rows**,
  scikit-learn 1.6.1, corpus digest
  `b8d6c89624cb2ed74dee8938effc4f5d8bd2086887880af8110d64be4ceade62`
  and training digest
  `646847fe52d60a93b1e7e09df020b6471c6c07a41288e84700951ebd444d0679`.

## Automated and real HTTP checks

```bash
python -m pytest -q
python -m ruff check .
python -m ruff check --isolated reports/build_final_report.py
python -m compileall -q src scripts tests reports
node --check src/static/app.js
python src/app.py --help
python scripts/setup_data.py --help
python scripts/browser_e2e.py --help
```

Observed: **44 passed, zero skipped, 14 matplotlib/pyparsing dependency warnings**
(first run 3.86 s); scoped Ruff, explicit report-builder lint, syntax/compilation
and help interfaces passed. Existing Ruff configuration does not cover all
legacy research files. Tests execute behavior rather than grep implementation
strings; integration cases fit the real classifier and use official named dev
annotations as smoke oracles. Their success is not an accuracy study.

Started the actual server with `python src/app.py --port 8766`, waited for
`GET /api/status` ready, then POSTed the documented dev-53 claim to `/api/verify`.
Observed **SUPPORT**, five sources, first document **45638119**, evidence score
**0.8468624303776686**. The browser also exercised other actual HTTP calls.
The Flask server remained loopback-only. Startup/HTTP error, busy and recovery
contracts are covered by the executable test suite, not all re-created manually
in the browser.

An additional real fit of `build_verifier()` on
`prepare_verifier_frames(splits=("train",))` under a warnings recorder reported
**`n_iter_=[60]`, `max_iter=4000`, zero ConvergenceWarnings**. This is a current
observation, not a historical loss curve or evidence of a convergence problem.

## Bounded browser acceptance: 19 checks

A dedicated named chrome-devtools-axi session successfully opened/snapshotted the
local app using the installed Brave binary. Against the real model:

```bash
# After opening the running app in an owned chrome-devtools-axi session:
chrome-devtools-axi run < scripts/browser_checks.js
chrome-devtools-axi run < scripts/browser_verdict_checks.js
chrome-devtools-axi run < scripts/browser_scope_checks.js
```

The three supplied scripts produced **15 PASS assertions**:

1. Ready state with 5,183 papers.
2. Official dev 53 rendered Potential support.
3. Gold source document 45638119 visible.
4. Two used sources plus three context sources.
5. Context/scores initially collapsed.
6. Result receives keyboard focus.
7. Additional context expands.
8. Scores and threshold 0.76 disclosed.
9. Official dev 249 rendered Potential contradiction.
10. Dev 1 related-but-insufficient evidence abstains.
11. Unknown vocabulary abstains with no invented evidence.
12. Unknown document error replaces stale results.
13. Restricted search shows only document 4983.
14. Clear resets inputs/results/focus.
15. Example fills text without inventing a result.

Four additional live-browser checks passed at **375 × 812**:

- Check button reachable by Tab from the populated claim field.
- Enter submits the real dev-53 example and focuses the support result.
- Result page has zero horizontal overflow at 375 px.
- Download handler emits a JSON Blob with matching claim, SUPPORT, five sources,
  document 45638119, corpus digest and filename `citationguard-report.json`.
  The anchor's OS-download action was intentionally suppressed while inspecting
  the actual emitted Blob; **a completed filesystem download is not claimed**.

Mobile initial/result and 1280 × 900 desktop result screenshots were captured
and visually inspected locally; no clipping/horizontal overflow was observed in
those states. Console inspection showed the expected HTTP 400 from the unknown
ID case, not an unexplained application exception. No synthetic screenshots
were added to the final PDF. The preserved Playwright suite's CLI help was
verified, but its full 18-assertion run was **not repeated** here. This is bounded
acceptance, not full accessibility, mobile-device, cross-browser or user testing.

## Research replay and limitations

The actual executable entry points ran successfully (all exit 0), with reference
artifacts preserved before any overwrite:

```bash
python src/phase5_analysis.py     # first, against committed Phase 4 reference
python src/phase3_pipeline.py
python src/phase4_evaluation.py
```

**Product path (Phase 5):** all **300/300** reference claim labels agreed.
Corpus-wide accuracy 0.4066667, macro F1 0.3011107, strict accuracy 0.3866667,
annotation-NEI verdict rate 15/112 = 0.1339286, coverage 66/300 = 0.22.
First-cited-paper strict accuracy 119/300 = 0.3966667, coverage 59/300.
The eight error-decomposition counts reproduced exactly: **97, 15, 19, 74, 17,
6, 63, 9**, in artifact order. Timings on this machine: startup 5.12 s,
mean inference 11.83 ms, p95 18.11 ms; these are not performance guarantees.

**Phase 3:** pair verifier metrics reproduced (accuracy 0.5427350,
macro F1 0.5403074, weighted F1 0.5398241). TF-IDF dev MRR was **0.4467836**,
not committed 0.4556750; Recall@5 0.4730560, Hit@5 0.6010638.

**Phase 4:** hybrid MRR **0.5779928** and BM25 MRR **0.5360650** reproduced;
the pair metrics reproduced. Train-CV threshold selection returned
**F1 threshold 0.40 / strict threshold 0.74**, not reference 0.44/0.76.
At the reselected strict point, dev macro F1 0.315510, strict accuracy 0.390,
annotation-NEI verdict rate 0.142857 and coverage 0.256667. Topic clusters also
changed. The product constant remains **0.76**, unchanged.

Consequences documented in README/report:

- Historical exact selection is not fully replayable without its full original
  environment/fold manifests. Stable app sorting is insufficient to promise it.
- Phase 4 chooses retriever family using dev MRR; its vocabulary sweep also uses
  dev. Blanket historical “all choices train-only” language is too strong.
- Phase 5 assumes the historical Phase 4 strict-system key `tau=0.76`; running
  it against the newly retuned Phase 4 output can fail the lookup. Preserve the
  committed reference or use separate checkouts; do not silently retune the app.
- The Phase 5 field `risk_at_strict_tau` is 1 - overall strict accuracy, not
  selective verdict risk. Count-derived selective risk is **1 - 19/66 = 0.7121**.
- Annotation-NEI does not prove absence of all evidence, and the historical
  statin anecdote does not establish a quantified annotation correction or an
  upper bound on true errors.

Generated Phase 3/4/5 output changes were restored to the reference before the
Phase 6 documentation commit. No historical scores or product code were altered
to make reproduction look exact.

## Final PDF validation

```bash
python -m pip install -r requirements-report.txt
python reports/build_final_report.py
pdfinfo F26-04_final_report.pdf
pdftotext -layout F26-04_final_report.pdf .tools/final.txt
pdftoppm -png -r 110 F26-04_final_report.pdf .tools/pdf-pages/page
```

Observed: a valid, unencrypted **14-page A4 PDF**, embedded fonts, native vector
architecture and end-to-end workflow diagrams, captions, page numbers and
consistent headings. All pages rendered successfully. Extracted text contains
abstract, objectives/scope, complete implemented methodology, split/provenance,
negative construction, training/inference, metrics/denominators, baselines,
error analysis, challenges, setup/reproduction, limitations/future work and
references. Every page/contact sheet was visually inspected, with full-size
inspection of diagrams, tables, commands and the final validation page. No
clipped tables/code, orphan spill pages, missing diagram text or footer overlap
remained. Two successive builds produced identical SHA-256 values.

Editable source: `reports/final_report.md`; builder:
`reports/build_final_report.py`; output: exactly `F26-04_final_report.pdf`.
No custom publishing framework or system-tool installation is required.

**Readiness:** bounded local research app and documentation delivery. Not a
production verification service; no merge/deployment or independent accuracy,
clinical, browser-download, Windows or CI readiness is asserted by these checks.
