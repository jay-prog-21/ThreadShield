# Data handling

Place the official UCI PhiUSIIL CSV in `data/raw/`. Its `URL` and `label` columns are the only fields read; UCI labels are `0` for phishing and `1` for legitimate. See the [UCI source](https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset) for attribution and its CC BY 4.0 terms. No dataset is bundled or downloaded automatically. Raw and processed data are ignored by Git. Training rejects oversized files, malformed rows, duplicate label conflicts, and invalid URL syntax.
