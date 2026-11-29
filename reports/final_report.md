# CitationGuard
## Final technical report

**Evidence-based scientific claim verification on SciFact**

**Project F26-04 | Artificial Intelligence | Phase 6**

Muhammad Asjad (24L-2570, Team Lead), Hamza Sheikh (24L-2500), and Haider Ali (24L-2522)

### Abstract

CitationGuard investigates whether a scientific claim is supported by cited abstract evidence. The implemented system combines sparse retrieval over 5,183 SciFact abstracts with a three-class, comparison-feature logistic-regression verifier. A local Flask application exposes exact evidence sentences, dataset identifiers, uncalibrated scores and downloadable provenance. Hybrid BM25 retrieves candidates; the first two sentences are verified jointly. A fixed evidence-score threshold of 0.76 permits a tentative SUPPORT or CONTRADICT verdict, otherwise the system abstains. It uses neither an LLM nor generative citations.

The supplied Phase 4/5 corpus-wide evaluation reports 0.301 macro F1, 0.387 strict accuracy, 0.134 unsupported-verdict rate and 22% coverage on 300 development claims. These are limited benchmark results, not production accuracy. High abstention, direction errors, incomplete annotations and environment-sensitive selection limit interpretation. This report separates historical evidence from checks repeated on the integrated Phase 6 implementation, documents the complete data-to-output workflow, and provides reproducible local setup and report-build instructions.

### Objectives and scope

The objectives are traceable evidence retrieval, explicit claim-versus-evidence classification, comparison against lexical and claim-only baselines, and an inspectable local user workflow. Scope is English scientific claims against the fixed SciFact abstracts, optionally restricted to a SciFact document ID. Web search, full-paper/PDF ingestion, medical advice, neural NLI, accounts, deployment and internet-wide fact checking are not implemented.

### Version and evidence boundary

The starting main was `0b5aa6f`: notebook and batch research scripts only. With explicit approval, existing website commits `df9e418` and `f9dd289` were integrated into `phase_6` as `8b40ff2` and `43565c6`. The existing cleaner UI and model operating point were retained; main was not merged into, and no deployment was performed. Sources of authority are executable code, committed artifacts and observed checks, not a claim that all earlier prose remains correct.

**Reading guide:** sections 1-4 describe implementation; sections 5-8 define and interpret evaluation; sections 9-10 give executable workflows; sections 11-13 record validation, limitations and references.

<!-- page -->
## 1. Architecture and end-to-end workflow

::: architecture

::: workflow

The server loads one model/index in the background, exposing loading/ready/error state and retry. The browser clears stale results and focuses new results. A lock limits inference to one request; busy calls return 503. Flask binds to loopback without debug/reloading.

<!-- page -->
## 2. Data, provenance and preprocessing

### Dataset and splits

SciFact [1] provides scientific claims, cited document IDs and sentence-level SUPPORT/CONTRADICT rationale annotations. The corpus contains 5,183 abstracts and 45,952 nonempty indexed sentences. Official splits are retained, not randomly re-divided. There are 809 train, 300 dev and 300 test claims; official test labels are hidden and no test accuracy is claimed. Dev has 124 SUPPORT, 64 CONTRADICT and 112 claims without annotated evidence. Only 505 train and 188 dev claims have gold sentences and enter retrieval scoring.

| Verifier rows | SUPPORT | CONTRADICT | NO_EVIDENCE | Total |
|---|---|---|---|---|
| Train | 616 | 341 | 355 | 1,312 |
| Dev | 216 | 122 | 130 | 468 |

A verifier row is a claim/document/rationale pair, not an independent claim. A claim may contribute multiple rationales, documents and negative pairs. Thus 468 pairs and 300 claims are different denominators; reported pair accuracy cannot be used as claim-level product accuracy.

### Acquisition and integrity

`scripts/setup_data.py` fetches the official S3 release or accepts an offline archive. It requires SHA-256 `11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be`, enforces size limits, and copies only four named JSONL members; arbitrary archive paths are not extracted. The raw corpus is checked again at app startup against digest `b8d6c89624cb2ed74dee8938effc4f5d8bd2086887880af8110d64be4ceade62`.

The two supplied train CSVs, concatenated in verification/no-evidence order with CRLF normalized to LF, have SHA-256 `646847fe52d60a93b1e7e09df020b6471c6c07a41288e84700951ebd444d0679`. This digest is reported for provenance, not enforced as a startup integrity gate. Raw JSONL sentence boundaries must remain unchanged: document ID and original zero-based sentence ID identify evidence.

### Implemented preprocessing

Notebook cells 1-49 acquire and inspect data, normalize whitespace, check empty/duplicate/missing records, join abstracts for EDA, and write the processed CSVs. The committed quality summary records zero duplicate corpus IDs, empty abstracts and missing referenced documents. This is a recorded dataset audit, not a general guarantee for future releases.

`create_evidence_pairs` emits one row per rationale, joining its valid original sentence indices and preserving label, split, claim and document metadata. Missing documents are skipped; out-of-range sentence indices are filtered. `create_no_evidence_docs` uses cited documents minus annotated evidence documents; it does not randomly sample unrelated corpus papers. These NO_EVIDENCE rows mean no annotation for that pair, not proven absence of scientific evidence.

The notebook stores whole negative abstracts. At model preparation, these are replaced by their two most claim-similar sentences, selected using unigram TF-IDF fitted on corpus sentences (English stop words removed, sublinear TF); selected sentences are joined in abstract order. Gold rationale inputs remain unchanged. Whole abstracts remain available for historical protocol A.

<!-- page -->
## 3. Retrieval implementation

### Baseline TF-IDF

`build_sentence_index` enumerates original abstracts, skips empty sentences without renumbering, and indexes each as title plus sentence. `run_retrieval` fits lowercase word unigrams/bigrams, English stop words removed, minimum document frequency 2, at most 50,000 features, sublinear term frequency and default L2 normalization. Queries are transformed with the same vocabulary; cosine similarity ranks all corpus sentences. Retrieval is unsupervised on the available fixed corpus, including papers associated with dev claims, but not fitted on dev labels.

### BM25 and hybrid scoring

`BM25Retriever` uses lowercase unigram counts with English stop words removed and minimum frequency 1. For term t in candidate d, IDF is log(1 + (N - df(t) + 0.5)/(df(t) + 0.5)); the term weight multiplies IDF by tf(t,d)(k1 + 1)/(tf(t,d) + k1(1 - b + b length(d)/mean_length)). Query counts are binarized. Sentence candidates include the paper title, and document candidates contain title plus the full abstract.

The selected parameters are k1 = 0.9 and b = 0.5. The hybrid score is minmax(sentence BM25) + 2.0 times minmax(abstract BM25), with min/max computed per query across the full candidate pool. A 1e-9 denominator floor avoids division by zero. The abstract score is broadcast to each sentence of that document. These are relevance scores, not probabilities or evidence labels.

### Selection actually present in code

Phase 4 searches k1 in {0.9, 1.2, 1.6}, b in {0.5, 0.75, 0.9}, and hybrid weight in {0, 0.25, 0.5, 1, 2}, maximizing training-claim MRR. It also reports a TF-IDF vocabulary sweep from 2,000 to the unrestricted vocabulary on dev. The sweep is descriptive; it is not a neural embedding experiment.

**Important protocol qualification:** `run_retrieval_eval` sets `best_retriever` to the family with highest dev MRR. Although numerical parameters are tuned on train, family selection therefore uses dev. Earlier reports' blanket statement that every choice is train-only is too strong. No new held-out set validates the final family/operating point. The app uses the historical fixed hybrid; it never retunes during startup.

### Ranking and restricted scope

App inference computes global scores, optionally filters by document, keeps scores greater than zero and uses stable descending sorting to return at most five sentences. Only the first two are used by the verifier. Restriction does not refit or renormalize the retriever to one paper. Unknown IDs produce an input error; zero candidates produce NO_EVIDENCE with null model scores and no fabricated sources.

Phase 3 scoring uses actual stable top-k lists. Phase 4's per-claim retrieval scorer instead assigns rank = 1 + count(scores strictly greater than the gold score), sharing the best rank among ties. It can be optimistic at tied cutoffs and is not identical to an actual stable top-k list. This explains small differences even between seemingly identical TF-IDF metrics; stable sorting alone does not solve vocabulary or CV-version effects.

<!-- page -->
## 4. Verifier, training and inference

### Representations and classifier

`build_verifier` combines three independently fitted TF-IDF blocks with eight standardized numeric features. Claim and evidence blocks use word unigrams/bigrams; claim-only words use unigrams. Each block has at most 40,000 features, min_df = 2 and sublinear TF. Unlike retrieval, the verifier keeps stop words, including negation. Claim-only words are regex-tokenized claim terms absent from the evidence token set. The comparison tokenizer uses lowercase `[a-z0-9]+`.

| Numeric feature | Implemented meaning |
|---|---|
| word_overlap | Unique claim terms also in evidence / max(claim terms, 1) |
| log_evidence_len | log(1 + number of evidence tokens) |
| claim_negations; evidence_negations | Number of distinct lexicon negation terms on each side |
| negation_mismatch | Only one side contains any negation term |
| claim_up_evidence_down | Claim has an up-word and evidence a down-word |
| claim_down_evidence_up | Reverse directional lexicon indicator |
| claim_numbers_missing | Digit-only claim tokens absent from evidence / max(number tokens, 1) |

`StandardScaler` fits these eight features on training data; TF-IDF vocabularies are also fitted on train pairs. The classifier is `LogisticRegression(solver="lbfgs", C=2.0, class_weight="balanced", max_iter=4000, random_state=42)`. It learns three classes, not a generative answer. The numeric tokenizer does not parse effect sizes, units, confidence intervals or entity/comparator binding.

### Training process and evidence limits

The product invokes `prepare_verifier_frames(splits=("train",))` and fits only the 1,312 train rows at every process startup; it does not load dev labels for training or save model weights. Phase 4 compares eight model factories with five-fold GroupKFold by claim ID. Rows for a held-out claim remain together. A code comment reports a C sweep {0.5, 1, 2, 4} and older reports describe aggregation alternatives; a complete executable sweep/log is not committed. These are historical selection claims, not newly verified experiments.

The original Phase 3 PDF says the older merged-text classifier converged in 25 iterations. That is not an iteration count for the current pair-feature model. No loss curve, epoch log or historical convergence failure is supplied. In a fresh Phase 6 fit on 1,312 rows, the current classifier recorded `n_iter_=[60]` and zero ConvergenceWarnings. `max_iter=4000` is a ceiling, not proof of 4,000 iterations or a training difficulty. No convergence problem or GPU requirement is invented here.

### Strict inference rule and outputs

For positive candidates the app joins the first two exact sentence texts in rank order, obtains class scores, and computes e = 1 - P(NO_EVIDENCE). If e < 0.76 it abstains; otherwise it selects the higher SUPPORT/CONTRADICT score. This is not ordinary three-class argmax. Scores are uncalibrated, not probabilities of truth. Fewer than two positive candidates are allowed; no-match inference bypasses the classifier.

A report contains claim, scope, label/reason, scores, threshold, up to five full evidence records with used/context roles, UTC timestamp, corpus/training digests and model/library metadata. The UI calls labels potential support, potential contradiction or insufficient evidence. A label applies to the joined input, not separately to each citation. JSON export is browser-local; no claim database is implemented.

<!-- page -->
## 5. Evaluation design and metric definitions

### Units, baselines and uncertainty

Retrieval scoring uses 188 dev claims with annotated gold evidence over 45,952 candidates. Gold sets union all annotated rationale sentence keys across documents. Verifier evaluation uses 468 dev pairs: gold rationale sentences for SUPPORT/CONTRADICT, and either whole negative abstracts (protocol A) or two similar sentences (protocol B). Claim-level evaluation uses all 300 dev claims. Its label is taken from the claim's evidence annotation set, or NO_EVIDENCE if empty; the code assumes a single label across a claim's rationales.

Phase 4 includes majority, claim-only, evidence-only, merged-text LR, balanced LR, LinearSVC, ComplementNB and the fixed pair-feature LR. The end-to-end claim-only baseline is separately trained with balanced weights. The oracle supplies annotated rationale text, or two sentences from the first cited paper for NEI claims; it is an empirical reference, not a mathematical upper bound for every possible system.

| Metric | Exact interpretation and denominator |
|---|---|
| Recall@k | Mean per-claim fraction of annotated gold sentences with rank <= k; 188 claims |
| Hit@k | Fraction of those 188 claims with at least one gold sentence in top k |
| MRR | Mean reciprocal rank of first gold sentence over those 188 claims |
| Accuracy | Correct predicted labels / pairs (468) or claims (300), as stated |
| Macro F1 | Arithmetic mean of SUPPORT, CONTRADICT and NO_EVIDENCE F1; all three labels included |
| Weighted F1 | Label-support-weighted class F1; reported by Phase 3 verifier |
| Strict accuracy | Correct claim label AND either correct NEI or at least one used gold sentence; / 300 |
| Hallucinated-verdict rate | SUPPORT/CONTRADICT verdicts among the 112 annotation-NEI claims; / 112 |
| Ungrounded-verdict rate | Issued verdicts without a used gold sentence / all issued verdicts |
| Coverage | SUPPORT/CONTRADICT verdicts / 300; abstentions are excluded |

Strict accuracy only requires one gold sentence, not a complete rationale set or proof that both sentences support the verdict. NO_EVIDENCE conflates annotation-NEI, low model confidence and lexical failure. The term hallucinated is operational shorthand for the annotation-relative metric, not an independent judgment that every such verdict is false.

### Threshold tuning

Phase 4 generates five-fold train out-of-fold verifier scores for joined top-two retrieval, scans thresholds 0.30-0.99 in 0.01 steps, selects macro-F1 maximum and the lowest threshold with train NEI verdict rate <= 10%. Committed values are 0.44 and 0.76. Retriever parameters remain fitted using the full training claim set during this CV, so it is not a fully nested estimate of the entire selection process. Threshold curves on dev are reporting analyses, not independent validation.

Seed 42 and 1,000 bootstrap resamples are implemented. Retrieval intervals resample claims; pair-model intervals cluster-resample by claim ID; pipeline accuracy intervals resample claims. Paired correctness comparisons use exact McNemar binomial tests. These intervals quantify sampling variation on this benchmark, not distribution shift, annotation error or model-selection bias.

<!-- page -->
## 6. Historical retrieval and verifier results

**Evidence status:** the tables on this page are committed Phase 4 results in `results/phase4_evaluation.json`, not a new production benchmark. Historical reports and notebook outputs provide context but are superseded where code or artifact definitions differ.

### Retrieval: annotated dev claims (n = 188)

| Retriever | MRR [95% CI] | Recall@5 | Hit@5 |
|---|---|---|---|
| TF-IDF | 0.456 [0.393, 0.515] | 0.476 | 0.601 |
| BM25 | 0.536 [0.480, 0.595] | 0.538 | 0.676 |
| Hybrid BM25 | 0.578 [0.517, 0.634] | 0.604 | 0.723 |

The paired hybrid-minus-TF-IDF mean reciprocal-rank gain is 0.122 [0.077, 0.174]. BM25 abstract Hit@1 is 0.713 and Hit@10 is 0.936, versus TF-IDF 0.548 and 0.856. The vocabulary sweep suggests diminishing benefit near 50,000 features on this dev set, not a universally optimal representation size.

### Verifier: oracle evidence dev pairs (n = 468)

| Model | A macro F1 | B macro F1 | B CONTRADICT F1 |
|---|---|---|---|
| Majority | 0.211 | 0.211 | 0.000 |
| Claim only | 0.398 | 0.398 | 0.140 |
| Evidence only | 0.521 | 0.415 | 0.080 |
| Original merged TF-IDF + LR | 0.522 | 0.414 | 0.103 |
| Balanced merged LR | 0.500 | 0.405 | 0.198 |
| LinearSVC | 0.479 | 0.406 | 0.148 |
| ComplementNB | 0.400 | 0.403 | 0.188 |
| Pair-feature LR | 0.641 | 0.540 | 0.290 |

Protocol B pair-feature accuracy is 254/468 = 0.543, macro F1 CI [0.486, 0.597], weighted F1 0.540, versus majority accuracy 216/468 = 0.462. Selected-model historical grouped train CV macro F1 is 0.615 +/- 0.013. The selected-versus-original McNemar discordances are 83 versus 34, p = 6.78e-6; dependent repeated rationale rows and exploratory comparisons still warrant caution.

| True label / predicted | SUPPORT | CONTRADICT | NO_EVIDENCE |
|---|---|---|---|
| SUPPORT (216) | 107 | 84 | 25 |
| CONTRADICT (122) | 80 | 36 | 6 |
| NO_EVIDENCE (130) | 13 | 6 | 111 |

The largest confusion is SUPPORT versus CONTRADICT. Negation retention, separate text blocks and explicit mismatch features improve the historical baseline but do not produce reliable semantic inference. Pair-model NO_EVIDENCE recall 111/130 is not 85% scientific accuracy; it measures one constructed pair class under oracle evidence.

<!-- page -->
## 7. End-to-end results and selective prediction

### Historical corpus-wide comparison: 300 dev claims

| System | Macro F1 | Strict acc. | NEI verdict rate | Coverage |
|---|---|---|---|---|
| Claim only | 0.410 | 0.220 | 0.411 | 0.657 |
| Retrieval, three-class argmax | 0.386 | 0.387 | 0.241 | 0.413 |
| F1 threshold 0.44 | 0.400 | 0.357 | 0.420 | 0.567 |
| Strict threshold 0.76 | 0.301 | 0.387 | 0.134 | 0.220 |
| Oracle evidence reference | 0.468 | 0.523 | 0.170 | 0.453 |

At the strict point, plain accuracy is 122/300 = 0.407 (historical Phase 4 bootstrap CI [0.347, 0.460]); strict correctness is 116/300. There are 66 asserted verdicts, 15/112 annotation-NEI verdicts, and 30/66 ungrounded verdicts. Only 19/66 issued verdicts are both label-correct and gold-grounded. The remaining 97 strict successes are correct NEI abstentions. Thus 0.387 strict accuracy does not imply that 38.7% of issued verdicts are trustworthy.

The 10% train criterion is not a dev guarantee: dev NEI verdict rate is 13.4%. Tuning for F1 raises it to 42.0%. Abstention changes coverage and unsupported-assertion behavior; it does not solve support-versus-contradiction errors.

### Historical Phase 5 product-path analysis

`results/phase5_analysis.json` records agreement with all 300 Phase 4 strict labels using the app's own inference path. Restriction to each claim's first cited paper gives top-two gold hit 134/188 = 0.713 versus 110/188 = 0.585 corpus-wide, strict accuracy 119/300 = 0.397, NEI verdict rate 14/112 = 0.125 and coverage 59/300 = 0.197. McNemar strict discordances are 9 versus 6, p = 0.607; this is not convincing evidence of a reliability improvement. It is one dataset protocol, not arbitrary user-supplied paper validation. The threshold is unchanged.

### Calibration and risk: avoid misleading fields

Phase 5 computes risk over score-ranked prefixes as one minus the share of issued directions that are both correct and grounded. Its discrete AURC is 0.758 across coverage 1/300 through 1. Evidence-score ECE is 0.152 across ten equal-width bins, comparing score with whether used evidence includes a gold sentence on an annotated-evidence claim. It is not calibration of claim truth or class-label correctness.

The stored field `risk_at_strict_tau` is actually 1 - overall strict accuracy = 0.613. It is not selective risk among verdicts. Correct strict-point selective risk from counts is 1 - 19/66 = 0.712. This report documents the discrepancy without changing the preserved analysis code or historical artifact.

The gold-retrieval ceiling for the existing strict metric is (112 + 110)/300 = 0.740 if every retrieved-gold claim and every NEI claim were correct. This is a diagnostic bound for fixed candidates and annotations, not evidence that a particular future model can attain it.

<!-- page -->
## 8. Error analysis, challenges and insights

### Recorded errors and subgroup observations

The historical strict decomposition totals 300: NEI correct abstention 97; NEI verdict 15; gold retrieved and correct 19, abstained 74, wrong direction 17; gold missed and correct-but-ungrounded 6, abstained 63, wrong direction 9. Over-abstention after a gold hit (74) is larger than any single retrieval-miss outcome, but all retrieval-miss outcomes total 78; saying it exceeds all retrieval failures would be incorrect.

Phase 4 pair-error slices show macro F1 0.373 for >20-token claims (69 pairs), versus 0.566 for <=10 (178 pairs) and 0.568 for 11-15 (168 pairs). High-overlap pairs (>0.7) score 0.695 F1 but contain only 19 examples. Claims containing numbers have accuracy 0.615 (161 pairs) versus 0.505 (307); this association does not prove numeric reasoning. Six train-fitted LSA/KMeans topic clusters show accuracy 0.308 for the associated/risk/cancer cluster (120 pairs), with a historical maximum-minus-minimum gap 0.442 among clusters with n >= 20. Clusters and small slices are exploratory, not demographic fairness certification.

Recorded claim 589 (gold SUPPORT) is predicted CONTRADICT with 0.984 score despite evidence reporting RR 0.83 [0.72, 0.96]. Comparator and confidence-interval reasoning are plausible explanations, not causal ablation findings. Historical product dev 51 (better breast cancer outcomes) is mislabeled SUPPORT while the top-two input mixes ALDH1 and a different gene. Cross-paper mixing and entity binding are potential mechanisms; the example does not independently establish causality.

Earlier Phase 5 prose suggests some annotation-NEI statin claims have plausible retrieved support/contradiction. An annotation gap is possible, but no adjudicated reannotation study exists. The 13.4% annotation-relative metric is not established as an upper bound on real-world error, and NEI does not mean no scientific evidence exists anywhere.

### Evidenced challenges and responses

The original negative abstracts exposed a length shortcut: a reported 98.5% length-only diagnostic appears in earlier prose, but no standalone executable diagnostic/log is supplied. Current code replaces negatives with two similar sentences. Residual length signal remains (gold rationale lengths vary); length is still a strong NO_EVIDENCE feature. This mitigation is not proof the shortcut is eliminated.

Contradiction weakness led to separate fields, retained stop words, balanced weighting and eight mismatch features. Historical fair-data macro F1 improves 0.414 to 0.540, but CONTRADICT F1 remains 0.290. Stable ranking resolves explicit sorting ties in the app; it does not make the complete research selection procedure version-independent. Phase 5 records NumPy/GroupKFold sensitivity and a reselected threshold 0.74, not 0.76. No complete environment lock/fold manifest is supplied for the original Phase 4 experiment.

Environment setup requires compatible Python wheels and verified raw data, not an API key. The earlier worker's browser bridge timed out; a later Windows Phase 5 record reports 18 Playwright assertions. Those are historical records, separate from current acceptance checks. No unsupported training-convergence difficulty or user study is claimed.

### Key insights

Fair negative construction and claim-only baselines expose shortcuts that headline accuracy hides. Retrieval gains do not automatically yield a correct direction. Abstention reduces annotation-NEI assertions at substantial coverage cost, while issued verdicts remain risky. Traceable provenance makes these failures inspectable but does not make a lexical model a scientific authority.

<!-- page -->
## 9. Installation and user workflow

All commands below run from the repository root on the integrated `phase_6` checkout. Use CPython 3.12, CPU and a current browser with JavaScript; no GPU or model credentials are required. Other Python versions are not certified here. Runtime pins are NumPy 2.2.6, pandas 2.2.3, SciPy 1.15.3, scikit-learn 1.6.1, matplotlib 3.10.3 and Flask 3.1.1. First setup requires package-index and public dataset access; afterwards inference works offline.

```bash
git clone --branch phase_6 https://github.com/Asjadamir/CitationGuard.git
cd CitationGuard
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/setup_data.py
python src/app.py
```

If the branch is not yet published, obtain the reviewed Phase 6 checkout rather than cloning default main and expecting the app. Windows PowerShell: use `py -3.12 -m venv .venv`, then `.\.venv\Scripts\Activate.ps1`; if activation is restricted, invoke `.\.venv\Scripts\python.exe` directly in place of `python`. POSIX examples use shell assignments/backslash continuation; in PowerShell set environment variables via `$env:NAME = "value"` and use single-line commands.

### Data layout and configuration

The installer writes `data/raw/scifact/data/{corpus,claims_train,claims_dev,claims_test}.jsonl`. Supplied `data/processed/` CSVs are also required; `corpus_clean.csv` cannot substitute for the original sentence index. Offline installation accepts `python scripts/setup_data.py --archive /path/to/data.tar.gz`. A custom install accepts `--destination /absolute/data`; then set `CITATIONGUARD_DATA_DIR` to that directory for the app. Research scripts use the standard raw path and do not honor this app override.

`python src/app.py --port 8001` selects a different loopback port. Optional `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` limit CPU oversubscription. For headless research use `MPLBACKEND=Agg` and a writable `MPLCONFIGDIR`. Startup builds the indexes and fits the verifier, rather than loading persisted weights. Wait for Ready; stop the owned server with Ctrl+C.

### Using the actual interface

Open http://127.0.0.1:8000. Enter one English claim, optionally open Options & examples and enter a numeric SciFact ID. Click Check evidence. A reproducible smoke example is "ALDH1 expression is associated with poorer prognosis in breast cancer." (official dev 53). Inspect the two used sentences, expand More related sentences and Scores & method, and review Provenance & limitations. Download report saves `citationguard-report.json`; it includes your claim and exact sources. Clear resets the form. Example buttons populate text but do not invent a result.

### Failure handling and interpretation

Missing/tampered data causes setup error, not a prediction: reinstall verified data and click Retry setup. Unknown IDs require a SciFact number, not a DOI/URL. Unknown vocabulary returns no matches and null scores; below-threshold results may show related text while abstaining. A busy/disconnected server requires retry; inputs are 3-2,000 characters and requests are limited to 16 KiB. Terminal logs contain setup diagnostics. No model API is called, but this is not a security/privacy audit and browser downloads contain the user's claim. Never expose Flask's development server publicly.

<!-- page -->
## 10. Training, evaluation and report reproduction

Run these commands in the activated environment at repository root after data setup. They execute the real scripts and overwrite tracked `results/` and `figures/`; preserve reference artifacts or use a separate checkout before reproducing. Keep the original CSVs for product training.

```bash
python src/phase5_analysis.py
python src/phase3_pipeline.py
python src/phase4_evaluation.py
```

Phase 3 trains/evaluates the independent retriever and oracle-pair verifier and writes `results/phase3_*` plus two figures. Phase 4 runs retrieval grids, A/B verifier comparisons, grouped CV, claim-level baselines/abstention and error slices; it writes `results/phase4_evaluation.json`, four CSVs and five plots. Phase 5 evaluates `ClaimVerifier.verify` in both search scopes, compares reference labels and writes `results/phase5_analysis.json`, product predictions and an error/selective plot. It expects the historical Phase 4 strict-system key with threshold 0.76. Rerunning Phase 4 first may select a different threshold/key and cause Phase 5 lookup failure: reproduce Phase 5 against the preserved reference artifacts separately, not an indiscriminately overwritten Phase 4 output.

### Notebook and tests

```bash
python -m pip install -r requirements-research.txt
python -m jupyter notebook F26-04.ipynb
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
node --check src/static/app.js
```

The notebook must start with the repository root as working directory. Cells 1-49 regenerate acquisition/preprocessing/EDA; later cells invoke model/evaluation functions. Its legacy extraction uses `tar.extractall` and only tests whether the extraction directory exists; prefer the integrity-checked installer for normal setup. Do not Run All expecting byte-identical historical reports. Notebook/download/kernel tools are optional and not needed for the app or command-line research scripts.

The tests cover input validation, threshold boundaries, literal source provenance, no-match bypass, document filtering, startup recovery, HTTP errors and real model inference. Without raw data four integration cases skip; a skip is not full validation. Test annotations name official SciFact smoke examples, not a new held-out benchmark. Ruff's existing config covers app/product/scripts/tests, not all legacy research or report files; syntax/lint scope must not be overstated.

For the preserved Playwright suite, run the server in terminal 1, then terminal 2:

```bash
python -m playwright install chromium
python scripts/browser_e2e.py --url http://127.0.0.1:8000 --out .browser
```

An installed Chrome/Edge may instead use `--channel chrome` / `msedge`. Set `PLAYWRIGHT_BROWSERS_PATH` to a project-local directory before browser installation if required; do not install missing system libraries without approval. These checks cover 18 assertions and save screenshots; they are not a full accessibility or browser-compatibility audit. `scripts/browser_*.js` are also supplied for chrome-devtools-axi acceptance.

### Editable final report and exact build

```bash
python -m pip install -r requirements-report.txt
python reports/build_final_report.py
```

Edit `reports/final_report.md`; the small ReportLab builder uses bundled fonts and embeds two native vector diagrams. It writes exactly `F26-04_final_report.pdf` at repository root, without raw data or running the app. Earlier phase builders remain available via `python reports/build_pdf.py 4` or `5`. PDF inspection can use `pdfinfo`, `pdftotext -layout` and `pdftoppm -png -r 120`; these external inspection tools are not runtime dependencies.

<!-- page -->
## 11. Phase 6 validation and readiness

### Evidence classification

Historical: original Phase 3 PDF, Phase 4 report/results and Phase 5 report/results/screenshots were supplied. The Windows Phase 5 record reports 44 tests and 18 browser assertions; the earlier worker reported 42 tests with browser timeout. Neither statement is substituted for validation of this combined checkout. All older reports are retained as historical sources, including their overstatements qualified in this report.

Observed on the integrated code (`43565c6`), Linux / CPython 3.12.16, pinned runtime, one BLAS thread: checks below were executed anew. Details and commands are in `docs/phase6_validation.md`. Historical research artifacts were restored after comparison, not replaced with new scores.

### Reproducibility boundaries

Dependencies are pinned at the main-package level, not a complete transitive lock. A Python 3.12 environment is the supported documented path. The original notebook metadata records 3.12.7; historical product checks used 3.12.11/3.12.16. Cross-platform training digests normalize CSV line endings; corpus JSONL requires exact verified bytes. Storing the digest does not guarantee model determinism on every BLAS/OS/library combination.

Stable inference sorting and a constant threshold support repeatable product behavior, but research reproduction is not byte-for-byte guaranteed. Historical NumPy-dependent TF-IDF vocabulary selection, GroupKFold tie ordering and topic clusters can change metrics/CV thresholds. The complete original Phase 4 environment and fold IDs are absent, as are runnable C/aggregation/length-only diagnostics. Their exact historical selection cannot be independently replayed from the supplied artifacts alone. CPU timing is environment-specific, not an SLA.

### Local readiness, not production readiness

The integrated app is ready for bounded local research inspection, not scientific or medical reliance. Tests validate the checked software contracts, not all browsers/states or secure hosting. No user study, clinical validation, deployment or merge is claimed.

### Fresh executable evidence

| Check | Observed Phase 6 outcome |
|---|---|
| Verified public data install | Archive checksum passed; startup reports 5,183 documents / 45,952 sentences |
| pytest, scoped Ruff, JS syntax | 44 passed, no skips; 14 dependency warnings; lint/syntax passed |
| Real HTTP inference | Dev 53 SUPPORT, gold document 45638119 and five exact sources returned |
| Browser via chrome-devtools-axi | 15 supplied assertions + 4 additional checks passed; real model, keyboard, focus and 375px overflow |
| Export boundary | JSON Blob, filename and displayed-claim/provenance parity checked; OS download suppressed |
| Product evaluation | 300/300 reference labels matched; strict accuracy 0.387, macro F1 0.301 |
| Research replay | Pair metrics reproduced; TF-IDF MRR 0.447, strict threshold 0.74 and F1 threshold 0.40 differ from reference |
| Final PDF | 14 pages; text extracted, diagrams/pages rendered and visually inspected; repeat build byte-identical |

No fresh full Playwright suite, OS download, Windows run or CI-green outcome is claimed. Screenshots were inspected locally; no synthetic UI figures are used.

<!-- page -->
## 12. Limitations and future work

### Limitations

Only a fixed, predominantly biomedical abstract collection is searched, not current literature or full papers. Domain shift, paraphrases, long/multi-condition claims, negation, numeric reasoning, populations and comparators remain difficult. Joined evidence may mix papers/entities. The top-five display and top-two judgment are distinct; retrieved context is not itself support. Annotation incompleteness affects benchmark metrics, while no adjudication quantifies that uncertainty.

The development set is small and repeatedly analyzed. Retriever-family selection and vocabulary sweeps use dev; train CV is not fully nested for retrieval tuning. Threshold tuning does not guarantee a future unsupported-verdict rate. Pair-level metrics use constructed negatives and repeated claims; they are not independent real-world user outcomes. Topic clusters are not protected demographic attributes. There is no external-domain holdout, successful user study or clinical evaluation.

Class scores and the evidence score are uncalibrated. Conservative coverage does not ensure high precision: historical strict-point grounded precision is only 19/66. A correct NEI abstention contributes to strict accuracy without demonstrating a correct asserted claim. The UI's cautious wording and exact provenance reduce misleading presentation but do not resolve the model's scientific limitations.

Operationally, training occurs at each process startup, one inference runs at a time, and there are no persisted weights, accounts or production hosting controls. Runtime transitive dependencies are not locked. The corpus override is app-only. No browser/deployment claim beyond the explicitly recorded checks is justified.

### Future work, not implemented commitments

First, freeze split/fold manifests and a complete environment; select retriever families and operating points without using the reporting set. Evaluate on a new domain and adjudicate a bounded sample of NEI claims before making reliability claims. Publish confidence intervals for selective precision and coverage, not just overall accuracy.

Next, evaluate per-sentence/entity-aware verification and a neural NLI cross-encoder to address direction/comparator errors. Compare dense retrieval and calibrated out-of-fold evidence scores against the current baselines. These are hypotheses for improvements, not experiments already performed. Keep deterministic provenance and explicit abstention as requirements for any replacement.

Before public hosting, obtain an explicit reliability/operating-point decision, review upstream dataset terms, measure resource/concurrency budgets, and add a production WSGI server, TLS/reverse proxy, access/rate controls, privacy/logging policy and monitoring. None is authorized or delivered by this report.

<!-- page -->
## 13. References and evidence sources

[1] Wadden, D., Lin, S., Lo, K., Wang, L. L., van Zuylen, M., Cohan, A. and Hajishirzi, H. (2020). Fact or Fiction: Verifying Scientific Claims. EMNLP. Dataset and release instructions: https://github.com/allenai/scifact

[2] Robertson, S. and Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval 3(4), 333-389. BM25 provides the lexical relevance model implemented here.

[3] Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research 12, 2825-2830. Implementation: TF-IDF, LR, grouped CV, metrics, SVD and clustering.

[4] Thorne, J., Vlachos, A., Christodoulopoulos, C. and Mittal, A. (2018). FEVER: a Large-scale Dataset for Fact Extraction and VERification. NAACL. The project's strict metric is inspired by evidence-aware scoring, not the full official FEVER scorer.

[5] CitationGuard repository evidence: `F26-04.ipynb`, `F26-04.pdf`, `src/phase3_pipeline.py`, `src/phase4_evaluation.py`, `src/product.py`, `src/app.py`, `src/phase5_analysis.py`, `results/`, `reports/phase4_report.md`, `reports/phase5_report.md` and `docs/phase6_validation.md`. These distinguish implementation, historical measurements and observations; no external user-study evidence is supplied.
