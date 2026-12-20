# Final Project Inventory

Completed 2026-12-20. The rebuilt project uses the Tranco membership heuristic
as its sole dataset source. “PHISHING” denotes a registrable domain absent
from the pinned Tranco snapshot; it is not a verified maliciousness label.

## Dataset

- Source: `../../dataset/raw/tranco/tranco_YZQXG.csv`, Tranco list `YZQXG`.
- List generated 2026-12-18; metadata retrieved 2026-12-20. The local CSV
  acquisition date is not recorded.
- Source rows: 1,000,000; SHA-256:
  `516b8b41fd1ffcc583b2862119d773f7eb2f235b69f4f94be113c967f29d8918`.
- Valid unique registrable domains: 999,085. Audit excluded 2 invalid DNS
  hostnames and 913 public-suffix-only names; normalized-domain and
  registrable-domain duplicate counts were both zero.
- Generated 999,085 NORMAL URLs and 999,085 deterministic synthetic
  non-Tranco PHISHING-heuristic URLs: 1,998,170 unique URLs total.
- Train: 699,963 examples per class (1,399,926 total).
- Validation: 149,543 examples per class (299,086 total).
- Test: 149,579 examples per class (299,158 total).
- Seed-42 split is grouped by source registrable domain; its synthetic pair
  remains in that split. Reported cross-split domain overlaps and
  NORMAL/synthetic-domain overlaps are zero.
- Full source, label, split, and URL-variation provenance:
  `../../dataset/processed/tranco_only/dataset_report.json`.

## Training

- Fresh random initialization; no previous checkpoint resumed.
- 8 epochs completed on Apple Silicon MPS; early stopping did not trigger.
- Seed 42; batch size 512; AdamW learning rate 0.001; weight decay 0.01;
  ReduceLROnPlateau scheduler; gradient clipping 1.0; patience 2.
- Transformer: byte-level tokenizer, maximum length 192, embedding size 64,
  4 attention heads, 2 encoder layers, feed-forward size 256, dropout 0.15,
  2 classes; 129,026 parameters.
- Best checkpoint selected by minimum validation loss:
  `../../models/tranco_only/best.pt`.
- Best validation loss: 0.000161834; best validation F1: 0.999979939.
- Validation-only threshold: 0.9995340109. At that threshold, validation
  accuracy was 0.999989969, ROC-AUC 0.999999939, and PR-AUC 0.999999938.
- Model configuration, tokenizer, last checkpoint, training history, and
  threshold are saved in `../../models/tranco_only/`.
- Full training and validation reports:
  `training_summary.json` and `validation_metrics.json`.
- No trained model files, source CSV, processed train/validation/test splits,
  or training configuration were changed by the later inference optimizations.

## Untouched Test Results

The test set was evaluated after checkpoint and threshold selection. All
metrics below measure agreement with the Tranco-membership heuristic labels,
not verified real-world phishing detection.

| Metric | Result |
|---|---:|
| Accuracy | 0.999983286 |
| Precision | 0.999986629 |
| Recall | 0.999979944 |
| F1 | 0.999983286 |
| ROC-AUC | 0.999996555 |
| PR-AUC | 0.999996511 |
| Specificity | 0.999986629 |
| False-positive rate | 0.000013371 |
| False-negative rate | 0.000020056 |

Confusion matrix: TN 149,577; FP 2; FN 3; TP 149,576. Per-class metrics and
the complete report are in `test_metrics.json`.

## Cleanup and Retained Files

Removed active obsolete artifacts:

- `models/verified_tranco_phishtank/` and its old checkpoints, tokenizer,
  configuration, and training history.
- `dataset/processed/verified_tranco_phishtank/` and the old URLhaus
  inspection report.
- `dataset/raw/phishtank/`, `dataset/raw/urlhaus/`, the duplicate
  `dataset/raw/tranco/tranco_top_50000.csv`, and
  `data/legitimate/verified_legitimate_urls.csv`.
- Old PhishTank preparation/inspection modules and their tests, old
  multi-source reports, and Python cache directories.

Retained the original Tranco CSV and source metadata, reusable Transformer,
byte-tokenizer, training, inference, API, and evaluation code, updated
documentation/configuration, and the new Tranco-only dataset, model, and
reports. The active `dataset/raw/` contains only the Tranco CSV and its
metadata.

Core retained source files include:
`dataset/prepare_tranco_only.py`, `dataset/dataset_loader.py`,
`dataset/url_utils.py`, `model/config.py`,
`model/transformer_classifier.py`, `tokenizer/url_tokenizer.py`,
`training/train.py`, `training/trainer.py`, `training/early_stopping.py`,
`inference/predict.py`, `api/main.py`, `evaluation/evaluate.py`,
`evaluation/metrics.py`, the active tests, `README.md`,
`configs/default.yaml`, and `requirements.txt`.

Both backup archives were preserved and passed gzip integrity checks:

- `../../backups/pre_dataset_correction.tar.gz` — SHA-256
  `ec3f2d18faf6fc90c65cac09a65370c3b42c5ae5eb7b378905216256720aba47`.
- `../../backups/project_pre_reset_20261220.tar.gz` — SHA-256
  `9a40adaaf7fd0d5eff0e1da5ec7cfc7453595c89856efcaaf04c3bd6086cf73a`.

## Verification and Limitations

- All 23 unit tests pass.
- HTTP smoke test passed on `127.0.0.1:8002`, including health, eight listed,
  non-listed, subdomain/path/query, HTTP, and IP URL cases; batch predictions;
  and invalid/empty input rejection (422).
- The API's final class is determined by exact PSL-normalized Tranco
  membership. Transformer scores are diagnostics only. A 1.0 output
  confidence means certainty about list membership, not certainty that a
  domain is safe or malicious.
- Normal API predictions skip Transformer inference by default while retaining
  the `transformer_diagnostic` response key as `null`; clients can opt in with
  `include_transformer_diagnostics: true`.
- Startup caches the PSL-normalized domain set at
  `../../dataset/processed/tranco_only/tranco_registrable_domains_cache.json`,
  bound to the Tranco CSV SHA-256 and protected by a cache-content digest.
- Performance measurement on this machine: predictor initialization fell
  from 5.94 s without a cache to 0.19 s with the cache (a one-time cache build
  took 6.34 s). Median direct single-URL prediction fell from 2.90 ms with
  diagnostics on to 0.004 ms with diagnostics off; warm HTTP prediction
  measured 0.48 ms median. Opt-in diagnostic inference remains available and
  measured 0.19–0.25 s on its first MPS call.
- The previous 23 unit tests plus 7 performance-focused tests pass (30 total).
- Tranco popularity is time-sensitive: a listed site can be compromised, and
  an absent site can be benign. Synthetic examples are not real phishing
  observations. High model metrics on these generated labels do not establish
  real-world phishing-detection performance.
