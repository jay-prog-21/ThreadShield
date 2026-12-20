"""Build a Tranco-membership heuristic dataset with synthetic non-list domains."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from dataset.url_utils import (
    _domains_for_url,
    _file_sha256,
    _normalize_domain,
    _url_error,
)

DEFAULT_TRANCO_PATH = Path("dataset/raw/tranco/tranco_YZQXG.csv")
DEFAULT_OUTPUT_DIR = Path("dataset/processed/tranco_only")
DEFAULT_SEED = 42
DEFAULT_SPLIT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
_SYNTHETIC_TAGS = (
    "secure",
    "login",
    "verify",
    "account",
    "update",
    "support",
    "confirm",
    "portal",
)
_URL_VARIANTS = (
    ("https_root", lambda host: f"https://{host}/"),
    ("https_www_root", lambda host: f"https://www.{host}/"),
    ("https_login", lambda host: f"https://{host}/login"),
    ("https_account", lambda host: f"https://{host}/account"),
    ("https_search_query", lambda host: f"https://{host}/search?q=test"),
    ("http_root", lambda host: f"http://{host}/"),
    ("https_subdomain", lambda host: f"https://subdomain.{host}/"),
    (
        "http_www_login_query",
        lambda host: f"http://www.{host}/login?next=%2Faccount",
    ),
)
_OUTPUT_COLUMNS = [
    "url",
    "label",
    "registrable_domain",
    "source_tranco_domain",
    "source_tranco_rank",
    "source_kind",
    "synthetic_transformation",
    "url_variation",
    "label_basis",
    "split",
]


def _read_tranco(path: Path) -> tuple[list[dict[str, Any]], set[str], dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Tranco source file does not exist: {path}")
    metadata_path = path.with_name("source_metadata.json")
    metadata: dict[str, Any] = {}
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        declared_hash = metadata.get("sha256")
        if declared_hash and declared_hash != _file_sha256(path):
            raise ValueError(f"Tranco source hash does not match {metadata_path}")

    entries: list[dict[str, Any]] = []
    normal_domains: set[str] = set()
    seen_normalized_domains: set[str] = set()
    input_rows = 0
    invalid_rows = 0
    invalid_registrable_domains = 0
    duplicate_domain_rows = 0
    duplicate_registrable_rows = 0
    previous_rank = 0
    with path.open(encoding="utf-8-sig", newline="") as source:
        for line_number, row in enumerate(csv.reader(source), start=1):
            input_rows += 1
            if len(row) != 2:
                invalid_rows += 1
                continue
            try:
                rank = int(row[0])
                source_domain = _normalize_domain(row[1])
            except (TypeError, ValueError):
                invalid_rows += 1
                continue
            if rank <= previous_rank:
                raise ValueError(
                    f"Tranco ranks are not strictly increasing at line {line_number}"
                )
            previous_rank = rank
            if source_domain in seen_normalized_domains:
                duplicate_domain_rows += 1
                continue
            seen_normalized_domains.add(source_domain)
            registrable_domain, _ = _domains_for_url(f"https://{source_domain}/")
            if registrable_domain is None:
                invalid_registrable_domains += 1
                continue
            if registrable_domain in normal_domains:
                duplicate_registrable_rows += 1
                continue
            normal_domains.add(registrable_domain)
            entries.append(
                {
                    "rank": rank,
                    "source_domain": source_domain,
                    "registrable_domain": registrable_domain,
                }
            )
    if not entries:
        raise ValueError(f"No valid Tranco registrable domains found in {path}")
    info = {
        "path": str(path),
        "sha256": _file_sha256(path),
        "metadata_path": str(metadata_path) if metadata else None,
        "metadata": metadata,
        "input_record_count": input_rows,
        "valid_unique_registrable_domain_count": len(entries),
        "invalid_row_count": invalid_rows,
        "invalid_dns_or_hostname_count": invalid_rows,
        "public_suffix_only_domain_count": invalid_registrable_domains,
        "duplicate_normalized_domain_count": duplicate_domain_rows,
        "duplicate_registrable_domain_count": duplicate_registrable_rows,
    }
    return entries, normal_domains, info


def _split_for_domain(domain: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{domain}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % 10_000
    if bucket < 7_000:
        return "train"
    if bucket < 8_500:
        return "validation"
    return "test"


def _synthetic_domain(
    source_domain: str,
    source_rank: int,
    normal_domains: set[str],
    used_synthetic_domains: set[str],
) -> tuple[str, str]:
    first_label = source_domain.split(".", 1)[0]
    slug = re.sub(r"[^a-z0-9]+", "-", first_label).strip("-")[:20].strip("-")
    slug = slug or "domain"
    for attempt in range(len(_SYNTHETIC_TAGS) * 8):
        tag = _SYNTHETIC_TAGS[attempt % len(_SYNTHETIC_TAGS)]
        variant = attempt // len(_SYNTHETIC_TAGS)
        variant_suffix = f"{variant}" if variant else ""
        synthetic = f"{slug}-{source_rank}-{tag}{variant_suffix}.com"
        try:
            synthetic = _normalize_domain(synthetic)
        except (TypeError, ValueError):
            continue
        registrable, _ = _domains_for_url(f"https://{synthetic}/")
        if (
            registrable == synthetic
            and synthetic not in normal_domains
            and synthetic not in used_synthetic_domains
        ):
            return synthetic, f"source-label-plus-rank-and-{tag}{variant_suffix}"
    raise RuntimeError(
        f"Could not generate a unique non-Tranco domain from {source_domain}"
    )


def _make_url(domain: str, source_rank: int, *, phishing: bool) -> tuple[str, str]:
    variant_index = (source_rank + (3 if phishing else 0)) % len(_URL_VARIANTS)
    for offset in range(len(_URL_VARIANTS)):
        variation, build = _URL_VARIANTS[
            (variant_index + offset) % len(_URL_VARIANTS)
        ]
        url = build(domain)
        error = _url_error(url)
        if error is not None:
            raise ValueError(f"Generated URL is invalid ({variation}): {error}")
        registrable, _ = _domains_for_url(url)
        if registrable == domain:
            return url, variation
    raise RuntimeError(
        f"No generated URL variant preserves expected registrable domain {domain}"
    )


def _write_record(
    writer: csv.DictWriter,
    *,
    url: str,
    label: int,
    domain: str,
    source_domain: str,
    rank: int,
    source_kind: str,
    transformation: str,
    variation: str,
    label_basis: str,
    split: str,
) -> None:
    writer.writerow(
        {
            "url": url,
            "label": label,
            "registrable_domain": domain,
            "source_tranco_domain": source_domain,
            "source_tranco_rank": rank,
            "source_kind": source_kind,
            "synthetic_transformation": transformation,
            "url_variation": variation,
            "label_basis": label_basis,
            "split": split,
        }
    )


def prepare_tranco_dataset(
    tranco_path: str | Path = DEFAULT_TRANCO_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Create balanced, domain-disjoint synthetic examples from Tranco alone."""
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing Tranco-only dataset: {destination}"
        )
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")

    source_path = Path(tranco_path)
    entries, normal_domains, source_info = _read_tranco(source_path)
    synthetic_domains: set[str] = set()
    generated_urls: set[str] = set()
    split_domain_counts: Counter[str] = Counter()
    domains_by_split: dict[str, set[str]] = {
        name: set() for name in DEFAULT_SPLIT_RATIOS
    }
    split_class_counts: dict[str, Counter[int]] = {
        name: Counter() for name in DEFAULT_SPLIT_RATIOS
    }
    split_template_counts: dict[str, Counter[str]] = {
        name: Counter() for name in DEFAULT_SPLIT_RATIOS
    }
    destination.mkdir(parents=True)
    handles = {
        name: (destination / f"{name}.csv").open(
            "w", encoding="utf-8", newline=""
        )
        for name in DEFAULT_SPLIT_RATIOS
    }
    writers = {
        name: csv.DictWriter(handle, fieldnames=_OUTPUT_COLUMNS)
        for name, handle in handles.items()
    }
    for writer in writers.values():
        writer.writeheader()
    try:
        for entry in entries:
            rank = entry["rank"]
            source_domain = entry["source_domain"]
            normal_domain = entry["registrable_domain"]
            split = _split_for_domain(normal_domain, seed)
            if split_domain_counts[normal_domain]:
                raise RuntimeError(f"Tranco domain assigned more than once: {normal_domain}")
            split_domain_counts[normal_domain] += 1

            normal_url, normal_variation = _make_url(
                normal_domain, rank, phishing=False
            )
            if normal_url in generated_urls:
                raise RuntimeError(f"Duplicate generated URL: {normal_url}")
            generated_urls.add(normal_url)
            domains_by_split[split].add(normal_domain)
            if normal_domain not in normal_domains:
                raise RuntimeError(f"NORMAL domain missing from Tranco set: {normal_domain}")
            _write_record(
                writers[split],
                url=normal_url,
                label=0,
                domain=normal_domain,
                source_domain=source_domain,
                rank=rank,
                source_kind="Tranco-listed-domain",
                transformation="",
                variation=normal_variation,
                label_basis="registrable_domain_is_in_Tranco_reference_list",
                split=split,
            )
            split_class_counts[split][0] += 1
            split_template_counts[split][normal_variation] += 1

            phishing_domain, transformation = _synthetic_domain(
                normal_domain, rank, normal_domains, synthetic_domains
            )
            if phishing_domain in normal_domains:
                raise RuntimeError(
                    f"Synthetic domain unexpectedly belongs to Tranco: {phishing_domain}"
                )
            synthetic_domains.add(phishing_domain)
            phishing_url, phishing_variation = _make_url(
                phishing_domain, rank, phishing=True
            )
            if phishing_url in generated_urls:
                raise RuntimeError(f"Duplicate generated URL: {phishing_url}")
            generated_urls.add(phishing_url)
            domains_by_split[split].add(phishing_domain)
            _write_record(
                writers[split],
                url=phishing_url,
                label=1,
                domain=phishing_domain,
                source_domain=source_domain,
                rank=rank,
                source_kind="synthetic-Tranco-derived-domain",
                transformation=transformation,
                variation=phishing_variation,
                label_basis=(
                    "synthetic_domain_not_in_Tranco; this is a heuristic negative "
                    "example, not a verified phishing URL"
                ),
                split=split,
            )
            split_class_counts[split][1] += 1
            split_template_counts[split][phishing_variation] += 1
    finally:
        for handle in handles.values():
            handle.close()

    if len(synthetic_domains) != len(normal_domains):
        raise RuntimeError(
            "Synthetic phishing domain count does not match valid Tranco domain count"
        )
    if normal_domains & synthetic_domains:
        raise RuntimeError("NORMAL and synthetic PHISHING registrable domains overlap")
    if split_domain_counts.total() != len(normal_domains):
        raise RuntimeError("Not every unique Tranco registrable domain was assigned once")
    split_names = list(domains_by_split)
    split_domain_overlaps = {
        f"{left}_{right}": len(domains_by_split[left] & domains_by_split[right])
        for index, left in enumerate(split_names)
        for right in split_names[index + 1 :]
    }
    if any(split_domain_overlaps.values()):
        raise RuntimeError(f"Registrable domains leak across splits: {split_domain_overlaps}")
    for split, counts in split_class_counts.items():
        if counts[0] == 0 or counts[1] == 0:
            raise RuntimeError(f"{split} split is missing one of the classes")
        if counts[0] != counts[1]:
            raise RuntimeError(f"{split} split is not class balanced: {dict(counts)}")

    split_counts = {
        name: {
            "records": split_class_counts[name].total(),
            "normal_label_0": split_class_counts[name][0],
            "synthetic_label_1": split_class_counts[name][1],
            "registrable_domain_groups": split_class_counts[name].total(),
            "url_variation_counts": dict(sorted(split_template_counts[name].items())),
        }
        for name in DEFAULT_SPLIT_RATIOS
    }
    report: dict[str, Any] = {
        "dataset_version": "tranco_only_membership_heuristic",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "label_mapping": {
            "0": "NORMAL: registrable domain is present in Tranco",
            "1": (
                "PHISHING heuristic label: synthetic registrable domain is absent "
                "from Tranco; not a claim of real maliciousness"
            ),
        },
        "heuristic_limitation": (
            "Labels are generated solely by Tranco registrable-domain membership. "
            "A domain absent from Tranco is not necessarily malicious, and a listed "
            "domain is not guaranteed safe. The label PHISHING is a project class "
            "name required by the heuristic, not verified threat intelligence."
        ),
        "source_policy": {
            "only_dataset_source": str(source_path),
            "external_datasets_used": [],
            "labels_imported_from_external_sources": False,
            "synthetic_non_tranco_domains_are_real_phishing_sites": False,
        },
        "tranco_source": source_info,
        "preparation": {
            "normal_domain_count": len(normal_domains),
            "synthetic_non_tranco_domain_count": len(synthetic_domains),
            "synthetic_domains_failed_generation": 0,
            "generated_url_count": sum(
                counts["records"] for counts in split_counts.values()
            ),
            "normal_url_count": sum(
                counts["normal_label_0"] for counts in split_counts.values()
            ),
            "synthetic_url_count": sum(
                counts["synthetic_label_1"] for counts in split_counts.values()
            ),
            "duplicate_normalized_urls": 0,
            "unique_normalized_url_count": len(generated_urls),
            "normal_phishing_registrable_domain_overlap": 0,
            "urls_accessed_or_visited": False,
            "url_normalization_check": (
                "Each output URL was parsed and its registrable domain was checked "
                "against the expected NORMAL or synthetic non-Tranco domain."
            ),
            "split_strategy": (
                "SHA-256(seed || registrable_domain) bucketed into fixed 70/15/15 "
                "train/validation/test ranges. Each source Tranco domain and its "
                "synthetic derivative are assigned to the same split."
            ),
            "split_domain_overlap_counts": split_domain_overlaps,
            "splits": split_counts,
        },
        "outputs": {
            name: str(destination / f"{name}.csv")
            for name in DEFAULT_SPLIT_RATIOS
        },
        "output_sha256": {
            name: _file_sha256(destination / f"{name}.csv")
            for name in DEFAULT_SPLIT_RATIOS
        },
    }
    report_path = destination / "dataset_report.json"
    report["outputs"]["report"] = str(report_path)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tranco", type=Path, default=DEFAULT_TRANCO_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    report = prepare_tranco_dataset(
        args.tranco, args.output_dir, seed=args.seed
    )
    print(json.dumps(report["preparation"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
