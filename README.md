# CitationGuard

**Evidence before certainty.** CitationGuard checks English scientific claims
against a fixed SciFact abstract collection using hybrid BM25 retrieval and a
three-class logistic-regression verifier. The local website shows tentative
support/contradiction or insufficient evidence, exact sources and JSON export.
It can optionally restrict search to a SciFact document ID.

> Experimental research software, **not a scientific or medical authority**.
> No web search, full-paper ingestion, generative citations or LLM is implemented.
> “Insufficient evidence” does not mean “false”; scores are uncalibrated.

**Phase 6:** [Final report (PDF)](F26-04_final_report.pdf) ·
[Editable source](reports/final_report.md) ·
[Current validation record](docs/phase6_validation.md).
The website was explicitly integrated from the preserved Phase 5 implementation;
starting main (`0b5aa6f`) contained only the notebook/batch workflow.

## Setup and start

Use **CPython 3.12**, a CPU and a current JavaScript-enabled browser. The verified
runtime pins in `requirements.txt` are NumPy 2.2.6, pandas 2.2.3, SciPy 1.15.3,
scikit-learn 1.6.1, matplotlib 3.10.3 and Flask 3.1.1. Other Python versions are
not certified here. No GPU, model API key or account is needed. Initial setup
requires internet access for packages and the public ~3 MB dataset archive;
subsequent inference is offline.

From a checkout containing the integrated **`phase_6`** branch:

```bash
git clone --branch phase_6 https://github.com/Asjadamir/CitationGuard.git
cd CitationGuard
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/setup_data.py
python src/app.py
```

Before the branch is published, use the supplied/reviewed Phase 6 checkout;
default main does not yet contain these application files.
All following commands run **from the repository root** in the activated venv.
On Windows PowerShell, create with `py -3.12 -m venv .venv` and activate with
`.\.venv\Scripts\Activate.ps1`. If activation is restricted, invoke
`.\.venv\Scripts\python.exe` directly instead of `python`.

Open **http://127.0.0.1:8000**. Startup indexes the corpus and trains on the
supplied **train CSVs only**; wait for “Ready · 5,183 papers”. No saved model
weights are required. Startup time depends on hardware. Stop with Ctrl+C.
The loopback-only Flask development server is **not for public hosting**.

### Data acquisition and layout

The installer checks archive SHA-256
`11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be`
and copies only named JSONL members, not arbitrary archive paths.

```text
data/raw/scifact/data/
  corpus.jsonl          # original sentence-level abstracts
  claims_train.jsonl
  claims_dev.jsonl
  claims_test.jsonl     # hidden labels; no test accuracy claimed
data/processed/
  verification_train.csv, verification_dev.csv
  no_evidence_train.csv, no_evidence_dev.csv
  corpus_clean.csv, data_quality_summary.csv
```

Raw data is untracked; processed CSVs are supplied. Both are required:
`corpus_clean.csv` cannot replace original sentence boundaries/IDs.
Offline: transfer the unchanged [official release](https://github.com/allenai/scifact)
archive and run `python scripts/setup_data.py --archive /path/to/data.tar.gz`.
A changed upstream archive fails closed; do not bypass the checksum.
To regenerate preprocessing/EDA CSVs, use cells 1–49 of `F26-04.ipynb` from the
repo root (optional notebook setup below). Prefer the verified installer over
the notebook's older unchecked `tar.extractall` download path.

### Configuration

- `python src/app.py --port 8001`: choose another local port.
- `python scripts/setup_data.py --destination /absolute/data`: custom raw location;
  set `CITATIONGUARD_DATA_DIR` to the directory containing `corpus.jsonl` for the app.
  Default: `data/raw/scifact/data/`. Research scripts still use the default path.
- Optional CPU limits: `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`.
- Headless plots: `MPLBACKEND=Agg`, `MPLCONFIGDIR=.cache/matplotlib`.

POSIX: `export NAME=value`; PowerShell: `$env:NAME = "value"`.
There are no service secrets. Claims are not persisted by the server or sent to
an external model; downloaded reports contain your input. This is not a privacy
or security audit.

## Use and interpret results

1. Enter one English claim (3–2,000 characters). For a smoke example use
   **“ALDH1 expression is associated with poorer prognosis in breast cancer.”**
2. Optionally open **Options & examples** and specify a numeric SciFact document
   ID, not a DOI/URL. Leave blank for all 5,183 papers / 45,952 sentences.
3. Click **Check evidence**. Review the two sentences used for the judgment,
   expand **More related sentences**, **Scores & method**, and provenance.
4. **Download report** saves `citationguard-report.json`; **Clear** resets inputs.

The model judges the first two positive-score retrieved sentences **jointly**,
possibly from different papers. Up to three more are context, not separately
verified citations. Sources preserve titles, exact sentence text, SciFact IDs,
original **zero-based** sentence IDs, retrieval scores and used/context roles.
Dataset IDs are not verified links to full papers.

A verdict requires `1 - P(NO_EVIDENCE) >= 0.76`, then chooses SUPPORT or
CONTRADICT; otherwise it abstains. No positive lexical matches means no
classifier call, no invented sources and null model scores. Relevance is not
support; model probabilities are not probabilities of truth.

Historical Phase 4/5 strict results on **300 dev claims**: macro F1 **0.301**,
strict accuracy **0.387**, annotation-NEI verdict rate **15/112 = 0.134**,
coverage **66/300 = 22%**. Only **19/66** issued verdicts were correct and
contained used gold evidence. Current product-path reproduction matched the
300 reference labels; this is **not independent production accuracy**.
See the final report for definitions, baselines, historical confidence intervals,
selection bias, annotation gaps and error analysis. Paraphrases, long claims,
entity/comparator binding, negation and statistical reasoning remain weak.

### JSON API

With the server ready (POSIX shell; PowerShell can use `curl.exe` or
`Invoke-RestMethod`):

```bash
curl http://127.0.0.1:8000/api/status
curl -H 'Content-Type: application/json' -d '{"claim":"ALDH1 expression is associated with poorer prognosis in breast cancer.","doc_id":""}' http://127.0.0.1:8000/api/verify
```

`GET /api/status` returns loading/ready/error and model provenance.
`POST /api/verify` accepts `claim` and optional numeric-string `doc_id`;
`POST /api/retry` retries failed setup. Errors return no verdict: 400 invalid
input, 413 oversized request, 503 not ready/busy, 500 unexpected inference failure.
No API endpoint fetches user-supplied URLs.

## Tests and evaluation

```bash
python -m pip install -r requirements-dev.txt
python scripts/setup_data.py
python -m pytest -q
python -m ruff check .
node --check src/static/app.js
```

Tests execute HTTP routes, failure/retry paths, retrieval/provenance, thresholds
and real trained inference. Four integration cases skip without raw SciFact;
skips are **not full validation**. Named official dev examples are smoke oracles,
not a new accuracy study. Ruff's existing scope covers app/product/scripts/tests,
not every legacy research/report file. CI configuration downloads verified data
and runs tests, scoped lint and JS syntax; it does not run browser acceptance.

Preserved browser suite (server running in another terminal):

```bash
python -m playwright install chromium
python scripts/browser_e2e.py --url http://127.0.0.1:8000 --out .browser
```

Use `--channel chrome` / `msedge` for an installed supported browser. For a
project-local download set `PLAYWRIGHT_BROWSERS_PATH` to `$PWD/.browser/browsers`
first (PowerShell: `"$PWD/.browser/browsers"`). Ask before installing missing
system libraries. Current bounded browser checks used chrome-devtools-axi;
see [the validation record](docs/phase6_validation.md), not the historical
screenshots, for what was actually observed on Phase 6.

Research scripts already use runtime dependencies. Run **Phase 5 against the
preserved Phase 4 reference before overwriting it**:

```bash
python src/phase5_analysis.py
python src/phase3_pipeline.py
python src/phase4_evaluation.py
```

These overwrite `results/phase{3,4,5}_*` CSV/JSON and `figures/phase{3,4,5}_*`.
Use a separate checkout or preserve references first. Phase 3 evaluates separate
retrieval/oracle-pair models; Phase 4 performs grids, grouped CV, baselines,
abstention and slices; Phase 5 evaluates the actual product inference path and
cited-paper mode. No command deploys or saves persistent model weights.

Exact historical selection is **not fully reproducible**: NumPy vocabulary/CV
fold tie ordering can change TF-IDF scores and the selected strict threshold
(0.74 rather than historical 0.76). Phase 4 also selects retriever family using
dev MRR. The app fixes 0.76; it does not retune. Phase 5 expects the historical
Phase 4 `tau=0.76` system key and can fail after a Phase 4 rerun changes that key.
Preserve/restore reference artifacts rather than editing thresholds to force a match.

Optional notebook tools:

```bash
python -m pip install -r requirements-research.txt
python -m jupyter notebook F26-04.ipynb
```

## Rebuild the final PDF

```bash
python -m pip install -r requirements-report.txt
python reports/build_final_report.py
```

Edit `reports/final_report.md`; the small ReportLab builder embeds vector
architecture/workflow diagrams and bundled fonts, writing exactly
[`F26-04_final_report.pdf`](F26-04_final_report.pdf). No dataset/app is needed.
Earlier reports remain historical; rebuild with `python reports/build_pdf.py 4`
or `5` (ReportLab required).

## Troubleshooting and boundaries

- **Missing/corrupt corpus:** rerun verified setup, then **Retry setup**.
- **Model setup error:** inspect terminal logs and supplied train CSVs; reinstall
  pinned requirements. Retries do not create duplicate concurrent loaders.
- **Port in use:** choose `--port 8001`; never stop an unrelated process.
- **Unknown ID/no matches:** use a SciFact ID or search all papers; rephrase terms.
  Related evidence with an abstention is expected, not a setup failure.
- **Busy/disconnected/timeout:** one inference runs at a time; retry after checking
  your local server. Errors are not verdicts; requests larger than 16 KiB fail.
- **Different research scores:** retain your environment/fold provenance; consult
  final report §3, §5 and §11. Stable app ranking is not full research determinism.

No deployment, merge or production reliability certification is included.
Public hosting would require a new operating-point decision, dataset-terms
review, domain evaluation, production server, TLS, rate/access controls and
privacy/monitoring policy. Dense retrieval/NLI are future research, not shipped features.

## Project map and credit

`src/app.py`, `src/product.py`, `src/templates/`, `src/static/`: local product.
`src/phase3_pipeline.py`, `src/phase4_evaluation.py`, `src/phase5_analysis.py`:
models/evaluation. `F26-04.ipynb`: preprocessing/EDA and experiment entry points.
`results/`, `figures/`: historical measurements. `F26-04.pdf` and
`reports/phase{4,5}_report.*`: earlier reports.

Retained Phase 3 fixes: two-sentence negatives, separate text/comparison features
with negation retained, balanced classes and stable ranking. The app retains
BM25 `k1=0.9, b=0.5`, hybrid weight `2.0`, top-two aggregation and threshold `0.76`.

**Team:** Muhammad Asjad (24L-2570, Lead), Hamza Sheikh (24L-2500),
Haider Ali (24L-2522). **Dataset:** [SciFact](https://github.com/allenai/scifact),
Wadden et al., *Fact or Fiction: Verifying Scientific Claims*, EMNLP 2020.
Built with scikit-learn, NumPy, SciPy, pandas, matplotlib, Flask and plain HTML/CSS/JS.
