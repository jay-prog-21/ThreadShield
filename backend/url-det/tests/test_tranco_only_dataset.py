import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from dataset.prepare_tranco_only import (
    _make_url,
    _synthetic_domain,
    prepare_tranco_dataset,
)
from dataset.url_utils import _domains_for_url


class TrancoOnlyDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.tranco_path = self.root / "tranco.csv"
        self.write_tranco()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def write_tranco(self) -> None:
        domains = [
            "google.com",
            "com",
            "_wildcard_.com",
            "www.google.com",
            *(f"normal{index}.org" for index in range(40)),
        ]
        with self.tranco_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            for rank, domain in enumerate(domains, start=1):
                writer.writerow([rank, domain])

    def test_builds_balanced_domain_disjoint_tranco_only_splits(self) -> None:
        output = self.root / "processed"
        report = prepare_tranco_dataset(self.tranco_path, output, seed=42)
        self.assertEqual(report["source_policy"]["external_datasets_used"], [])
        self.assertEqual(report["preparation"]["normal_domain_count"], 41)
        self.assertEqual(report["preparation"]["synthetic_non_tranco_domain_count"], 41)
        self.assertEqual(report["preparation"]["generated_url_count"], 82)
        for split in ("train", "validation", "test"):
            self.assertEqual(
                hashlib.sha256(Path(report["outputs"][split]).read_bytes()).hexdigest(),
                report["output_sha256"][split],
            )
        self.assertEqual(report["tranco_source"]["invalid_row_count"], 1)
        self.assertEqual(report["tranco_source"]["public_suffix_only_domain_count"], 1)

        frames = {
            split: pd.read_csv(output / f"{split}.csv", dtype=str, keep_default_na=False)
            for split in ("train", "validation", "test")
        }
        source_split: dict[str, str] = {}
        all_urls: set[str] = set()
        normal_domains: set[str] = set()
        synthetic_domains: set[str] = set()
        registrable_domain_splits: dict[str, str] = {}
        for split, frame in frames.items():
            self.assertEqual(set(frame.label), {"0", "1"})
            self.assertEqual((frame.label == "0").sum(), (frame.label == "1").sum())
            self.assertEqual(set(frame.split), {split})
            self.assertTrue(frame.source_tranco_domain.ne("").all())
            self.assertTrue(frame.label_basis.ne("").all())
            for row in frame.to_dict(orient="records"):
                registrable, _ = _domains_for_url(row["url"])
                self.assertEqual(registrable, row["registrable_domain"])
                previous_split = registrable_domain_splits.get(registrable)
                if previous_split is not None:
                    self.assertEqual(previous_split, split)
                registrable_domain_splits[registrable] = split
                existing_split = source_split.get(row["source_tranco_domain"])
                if existing_split is not None:
                    self.assertEqual(existing_split, split)
                source_split[row["source_tranco_domain"]] = split
                self.assertNotIn(row["url"], all_urls)
                all_urls.add(row["url"])
                if row["label"] == "0":
                    normal_domains.add(registrable)
                    self.assertIn(registrable, {
                        "google.com",
                        *(f"normal{index}.org" for index in range(40)),
                    })
                else:
                    synthetic_domains.add(registrable)
                    self.assertNotIn(registrable, {
                        "google.com",
                        *(f"normal{index}.org" for index in range(40)),
                    })
                    self.assertIn("synthetic", row["source_kind"])
        self.assertEqual(normal_domains & synthetic_domains, set())
        self.assertEqual(len(all_urls), 82)
        self.assertEqual(len(registrable_domain_splits), 82)
        self.assertEqual(
            {name: counts["records"] for name, counts in report["preparation"]["splits"].items()},
            {name: len(frame) for name, frame in frames.items()},
        )
        self.assertEqual(
            set(frames["train"].url) & set(frames["validation"].url), set()
        )

    def test_split_assignments_are_reproducible(self) -> None:
        first = prepare_tranco_dataset(
            self.tranco_path, self.root / "first", seed=42
        )
        second = prepare_tranco_dataset(
            self.tranco_path, self.root / "second", seed=42
        )
        for split in ("train", "validation", "test"):
            first_rows = pd.read_csv(first["outputs"][split]).sort_values("url")
            second_rows = pd.read_csv(second["outputs"][split]).sort_values("url")
            self.assertEqual(first_rows.url.tolist(), second_rows.url.tolist())

    def test_refuses_to_overwrite_a_processed_dataset(self) -> None:
        output = self.root / "processed"
        output.mkdir()
        with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
            prepare_tranco_dataset(self.tranco_path, output)

    def test_psl_edge_domains_get_only_membership_preserving_variants(self) -> None:
        normal_domains = {"run.app", "city.nagoya.jp"}
        used_synthetic_domains: set[str] = set()
        url, _ = _make_url("run.app", 441, phishing=False)
        self.assertEqual(_domains_for_url(url)[0], "run.app")

        synthetic, _ = _synthetic_domain(
            "city.nagoya.jp", 442, normal_domains, used_synthetic_domains
        )
        self.assertEqual(_domains_for_url(f"https://{synthetic}/")[0], synthetic)
        self.assertNotIn(synthetic, normal_domains)

    def test_rejects_changed_tranco_snapshot_hash(self) -> None:
        digest = hashlib.sha256(self.tranco_path.read_bytes()).hexdigest()
        self.tranco_path.with_name("source_metadata.json").write_text(
            json.dumps({"sha256": digest}), encoding="utf-8"
        )
        self.tranco_path.write_text("1,changed.com\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "source hash does not match"):
            prepare_tranco_dataset(self.tranco_path, self.root / "changed")


if __name__ == "__main__":
    unittest.main()
