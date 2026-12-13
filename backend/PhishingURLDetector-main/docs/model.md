# Model card — PhishingURLDetector 1.0.0

| Field | Description |
| --- | --- |
| Purpose | Triage phishing risk from the URL string alone. |
| Model type | Standardized lexical features and class-weighted logistic regression. |
| Training dataset | Operator-supplied UCI PhiUSIIL CSV, `URL` and `label` only; CC BY 4.0 attribution required. No data bundled. |
| Feature set | URL/host lengths, dots, subdomains, character ratios, scheme, IP host, keywords, path/query lengths, entropy, punycode, hyphens, `@`, percent encoding. |
| Evaluation metrics | Precision, recall, F1, ROC-AUC, PR-AUC, FPR, FNR, confusion matrix, class support, written to per-training metadata. No default score is claimed. |
| Version | Artifact format `phishing-url-logreg-v1`; model version set at training, initially `1.0.0`. |
| Intended use | Analyst triage and secondary signals in a phishing defense workflow. |
| Out-of-scope use | Sole automated blocking control, claim of confirmed maliciousness, or proof a URL is safe. |

## Known limitations and bias

Lexical signals cannot inspect webpage content, redirects, compromised legitimate domains, or actual site behavior. Source collection and label quality may favor specific campaigns or languages. Hostname-grouped random evaluation does not replace future-period testing. False positives can disproportionately affect unfamiliar internationalized or nonstandard URL formats. Compare performance by host type and time window before deployment.

## Security considerations

Do not fetch candidate URLs. Protect and review training data against poisoning. JSON model artifacts prevent executable Python deserialization but need trusted storage and release provenance. Preserve privacy by not logging URL text. Treat confidence as a model estimate subject to calibration drift, not certainty.
