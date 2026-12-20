"""Tranco-membership heuristic inference with Transformer diagnostics."""

import argparse
import csv
import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

import torch

from dataset.url_utils import (
    _domains_for_url,
    _file_sha256,
    _normalize_domain,
    _url_error,
)
from model.config import ModelConfig
from model.transformer_classifier import TransformerURLClassifier
from tokenizer.url_tokenizer import URLTokenizer
from training.trainer import choose_device


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models/tranco_only"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports/tranco_only"
DEFAULT_TRANCO_PATH = PROJECT_ROOT / "dataset/raw/tranco/tranco_YZQXG.csv"
DEFAULT_TRANCO_CACHE_PATH = (
    PROJECT_ROOT
    / "dataset/processed/tranco_only/tranco_registrable_domains_cache.json"
)
CACHE_SCHEMA_VERSION = 1
LOGGER = logging.getLogger(__name__)


def _domains_sha256(domains: list[str]) -> str:
    digest = hashlib.sha256()
    for domain in domains:
        digest.update(domain.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _load_domain_cache(cache_path: Path, source_sha256: str) -> set[str] | None:
    try:
        with cache_path.open(encoding="utf-8") as source:
            cache = json.load(source)
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        LOGGER.warning("Cannot read Tranco domain cache %s; rebuilding: %s", cache_path, error)
        return None

    domains = cache.get("registrable_domains") if isinstance(cache, dict) else None
    if (
        not isinstance(cache, dict)
        or cache.get("schema_version") != CACHE_SCHEMA_VERSION
        or cache.get("source_sha256") != source_sha256
        or not isinstance(domains, list)
        or cache.get("domain_count") != len(domains)
        or not isinstance(cache.get("registrable_domains_sha256"), str)
    ):
        LOGGER.warning("Tranco domain cache %s is stale or malformed; rebuilding", cache_path)
        return None

    previous_domain = ""
    for domain in domains:
        if (
            not isinstance(domain, str)
            or not domain
            or not domain.isascii()
            or domain <= previous_domain
        ):
            LOGGER.warning("Tranco domain cache %s has invalid entries; rebuilding", cache_path)
            return None
        previous_domain = domain
    if _domains_sha256(domains) != cache["registrable_domains_sha256"]:
        LOGGER.warning("Tranco domain cache %s failed its content hash; rebuilding", cache_path)
        return None
    return set(domains)


def _write_domain_cache(
    cache_path: Path,
    source_sha256: str,
    domains: set[str],
) -> None:
    temporary_path: Path | None = None
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        ordered_domains = sorted(domains)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=cache_path.parent,
            prefix=f"{cache_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(
                {
                    "schema_version": CACHE_SCHEMA_VERSION,
                    "source_sha256": source_sha256,
                    "domain_count": len(ordered_domains),
                    "registrable_domains_sha256": _domains_sha256(ordered_domains),
                    "registrable_domains": ordered_domains,
                },
                temporary_file,
                separators=(",", ":"),
            )
            temporary_file.write("\n")
        os.replace(temporary_path, cache_path)
        temporary_path = None
    except OSError as error:
        LOGGER.warning("Cannot write Tranco domain cache %s: %s", cache_path, error)
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError as error:
                LOGGER.warning("Cannot remove temporary Tranco cache %s: %s", temporary_path, error)


def load_tranco_registrable_domains(
    path: str | Path,
    *,
    cache_path: str | Path | None = None,
) -> set[str]:
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Tranco reference list does not exist: {source_path}")
    source_sha256 = _file_sha256(source_path)
    metadata_path = source_path.with_name("source_metadata.json")
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        declared_hash = metadata.get("sha256")
        if declared_hash and declared_hash != source_sha256:
            raise ValueError(f"Tranco source hash does not match {metadata_path}")

    if cache_path is None:
        cache_file = (
            DEFAULT_TRANCO_CACHE_PATH
            if source_path.resolve() == DEFAULT_TRANCO_PATH.resolve()
            else source_path.with_name(f"{source_path.stem}.registrable_domains.json")
        )
    else:
        cache_file = Path(cache_path)
    cached_domains = _load_domain_cache(cache_file, source_sha256)
    if cached_domains is not None:
        return cached_domains

    domains: set[str] = set()
    previous_rank = 0
    with source_path.open(encoding="utf-8-sig", newline="") as source:
        for line_number, row in enumerate(csv.reader(source), start=1):
            if len(row) != 2:
                raise ValueError(f"Invalid Tranco CSV row at line {line_number}")
            try:
                rank = int(row[0])
                host = _normalize_domain(row[1])
            except (TypeError, ValueError):
                continue
            if rank <= previous_rank:
                raise ValueError(
                    f"Tranco ranks are not strictly increasing at line {line_number}"
                )
            previous_rank = rank
            registrable, _ = _domains_for_url(f"https://{host}/")
            if registrable is not None:
                domains.add(registrable)
    if not domains:
        raise ValueError(f"Tranco reference list has no registrable domains: {source_path}")
    _write_domain_cache(cache_file, source_sha256, domains)
    return domains


class TransformerURLPredictor:
    """Return Transformer scores without applying the Tranco membership rule."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        tokenizer_path: str | Path,
        summary_path: str | Path,
        *,
        device: str = "auto",
        batch_size: int = 128,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.device = choose_device(device)
        self.batch_size = batch_size
        checkpoint_path = Path(checkpoint_path)
        tokenizer_path = Path(tokenizer_path)
        summary_path = Path(summary_path)
        for path in (checkpoint_path, tokenizer_path, summary_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required model file not found: {path}")

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.threshold = float(summary["threshold"])
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("Invalid classification threshold")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.model_config = ModelConfig.from_dict(checkpoint["model_config"])
        self.tokenizer = URLTokenizer.from_config(tokenizer_path)
        if self.tokenizer.vocab_size != self.model_config.vocab_size:
            raise ValueError("Tokenizer and model vocabulary sizes do not match")
        if self.tokenizer.max_length != self.model_config.max_sequence_length:
            raise ValueError("Tokenizer and model maximum sequence lengths do not match")
        if self.tokenizer.PAD_TOKEN_ID != self.model_config.pad_token_id:
            raise ValueError("Tokenizer and model padding token IDs do not match")
        self.model = TransformerURLClassifier(self.model_config).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        seed = checkpoint.get("training_config", {}).get("seed", "unknown")
        epoch = checkpoint.get("epoch", "unknown")
        self.model_version = f"url-det-transformer-seed-{seed}-epoch-{epoch}"

    def predict_batch(self, urls: list[str]) -> list[dict[str, Any]]:
        if isinstance(urls, str):
            raise TypeError("Pass a collection of URLs, not a single string")
        if not urls:
            return []
        for url in urls:
            if not isinstance(url, str):
                raise TypeError("Every URL must be a string")
            if not url.strip():
                raise ValueError("URLs must not be empty")
            url_error = _url_error(url)
            if url_error is not None:
                raise ValueError(f"Invalid URL: {url_error}")

        results: list[dict[str, Any]] = []
        for start in range(0, len(urls), self.batch_size):
            batch_urls = urls[start : start + self.batch_size]
            encoded = self.tokenizer.batch_encode(
                batch_urls, padding=True, truncation=True
            )
            input_ids = torch.tensor(
                encoded["input_ids"], dtype=torch.long, device=self.device
            )
            attention_mask = torch.tensor(
                encoded["attention_mask"], dtype=torch.long, device=self.device
            )
            with torch.inference_mode():
                probabilities = torch.softmax(
                    self.model(input_ids, attention_mask), dim=1
                )
            for url, pair in zip(batch_urls, probabilities.cpu().tolist()):
                class_id = int(pair[1] >= self.threshold)
                results.append(
                    {
                        "predicted_class": class_id,
                        "predicted_label": "PHISHING" if class_id else "NORMAL",
                        "normal_probability": float(pair[0]),
                        "phishing_probability": float(pair[1]),
                        "confidence_score": float(max(pair)),
                        "threshold": self.threshold,
                        "model_version": self.model_version,
                    }
                )
        return results


class TrancoURLPredictor:
    """Apply exact Tranco registrable-domain membership as the final decision."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_MODEL_DIR / "best.pt",
        tokenizer_path: str | Path = DEFAULT_MODEL_DIR / "tokenizer.json",
        summary_path: str | Path = DEFAULT_REPORT_DIR / "training_summary.json",
        tranco_path: str | Path = DEFAULT_TRANCO_PATH,
        *,
        device: str = "auto",
        batch_size: int = 128,
    ) -> None:
        self.transformer = TransformerURLPredictor(
            checkpoint_path,
            tokenizer_path,
            summary_path,
            device=device,
            batch_size=batch_size,
        )
        self.tranco_domains = load_tranco_registrable_domains(tranco_path)
        self.device = self.transformer.device
        self.model_version = self.transformer.model_version

    def predict_batch(
        self,
        urls: Iterable[str],
        *,
        include_transformer_diagnostics: bool = False,
    ) -> list[dict[str, Any]]:
        if isinstance(urls, str):
            raise TypeError("Pass a collection of URLs, not a single string")
        url_list = list(urls)
        if not url_list:
            return []
        for url in url_list:
            if not isinstance(url, str):
                raise TypeError("Every URL must be a string")
            if not url.strip():
                raise ValueError("URLs must not be empty")
            url_error = _url_error(url)
            if url_error is not None:
                raise ValueError(f"Invalid URL: {url_error}")

        model_results = (
            self.transformer.predict_batch(url_list)
            if include_transformer_diagnostics
            else None
        )
        results: list[dict[str, Any]] = []
        for index, url in enumerate(url_list):
            registrable_domain, _ = _domains_for_url(url)
            is_normal = (
                registrable_domain is not None
                and registrable_domain in self.tranco_domains
            )
            label = "NORMAL" if is_normal else "PHISHING"
            explanation = (
                "The normalized registrable domain is present in the Tranco "
                "reference list."
                if is_normal
                else (
                    "The normalized registrable domain is not present in the "
                    "Tranco reference list. This is a heuristic classification, "
                    "not confirmation of malicious activity."
                )
            )
            if registrable_domain is None:
                explanation = (
                    "No registrable domain could be derived using the Public "
                    "Suffix List. This is a heuristic classification, not "
                    "confirmation of malicious activity."
                )
            results.append(
                {
                    "input_url": url,
                    "url": url,
                    "normalized_registrable_domain": registrable_domain,
                    "predicted_class": 0 if is_normal else 1,
                    "label": label,
                    "prediction": label,
                    "confidence_score": 1.0,
                    "confidence_basis": (
                        "deterministic reference-list membership; this is not "
                        "confidence that a domain is safe or malicious"
                    ),
                    "explanation": explanation,
                    "transformer_diagnostic": (
                        {
                            **model_results[index],
                            "confidence_score_is_model_probability": True,
                        }
                        if model_results is not None
                        else None
                    ),
                }
            )
        return results

    def predict(
        self,
        url: str,
        *,
        include_transformer_diagnostics: bool = False,
    ) -> dict[str, Any]:
        return self.predict_batch(
            [url],
            include_transformer_diagnostics=include_transformer_diagnostics,
        )[0]


URLPredictor = TrancoURLPredictor


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urls", nargs="+")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_MODEL_DIR / "best.pt")
    parser.add_argument(
        "--tokenizer", type=Path, default=DEFAULT_MODEL_DIR / "tokenizer.json"
    )
    parser.add_argument(
        "--summary", type=Path, default=DEFAULT_REPORT_DIR / "training_summary.json"
    )
    parser.add_argument("--tranco", type=Path, default=DEFAULT_TRANCO_PATH)
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    args = parser.parse_args()
    predictor = TrancoURLPredictor(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        summary_path=args.summary,
        tranco_path=args.tranco,
        device=args.device,
    )
    print(
        json.dumps(
            predictor.predict_batch(args.urls), indent=2, ensure_ascii=False
        )
    )
