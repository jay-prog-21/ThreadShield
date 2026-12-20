import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from inference.predict import TrancoURLPredictor, load_tranco_registrable_domains
from model.config import ModelConfig
from model.transformer_classifier import TransformerURLClassifier
from tokenizer.url_tokenizer import URLTokenizer
from training.trainer import TrainingConfig, save_checkpoint


class InferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.model_config = ModelConfig(
            embedding_dim=8,
            num_heads=2,
            num_layers=1,
            feedforward_dim=16,
            max_sequence_length=64,
            dropout=0.0,
        )
        self.checkpoint_path = self.root / "best.pt"
        save_checkpoint(
            self.checkpoint_path,
            model=TransformerURLClassifier(self.model_config),
            model_config=self.model_config,
            training_config=TrainingConfig(seed=5, device="cpu"),
            epoch=1,
        )
        self.tokenizer_path = self.root / "tokenizer.json"
        URLTokenizer(max_length=64).save_config(self.tokenizer_path)
        self.summary_path = self.root / "training_summary.json"
        self.summary_path.write_text(json.dumps({"threshold": 0.5}), encoding="utf-8")
        self.tranco_path = self.root / "tranco.csv"
        self.tranco_path.write_text(
            "1,google.com\n2,github.com\n3,example.co.uk\n4,com\n",
            encoding="utf-8",
        )
        digest = hashlib.sha256(self.tranco_path.read_bytes()).hexdigest()
        self.tranco_path.with_name("source_metadata.json").write_text(
            json.dumps({"sha256": digest}), encoding="utf-8"
        )

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def predictor(self) -> TrancoURLPredictor:
        return TrancoURLPredictor(
            self.checkpoint_path,
            self.tokenizer_path,
            self.summary_path,
            self.tranco_path,
            device="cpu",
            batch_size=4,
        )

    def test_exact_membership_handles_normal_forms_and_synthetic_non_members(self) -> None:
        predictor = self.predictor()
        urls = [
            "https://google.com",
            "https://www.google.com",
            "https://github.com/login",
            "http://sub.example.co.uk/search?q=test",
            "https://unknown-example-domain.com",
            "http://192.0.2.1/login",
        ]
        with patch.object(
            predictor.transformer,
            "predict_batch",
            side_effect=AssertionError("diagnostics are disabled by default"),
        ) as transformer_predict:
            results = predictor.predict_batch(urls)
        transformer_predict.assert_not_called()
        self.assertEqual([row["predicted_class"] for row in results], [0, 0, 0, 0, 1, 1])
        self.assertEqual([row["label"] for row in results], [
            "NORMAL", "NORMAL", "NORMAL", "NORMAL", "PHISHING", "PHISHING"
        ])
        self.assertTrue(all(row["confidence_score"] == 1.0 for row in results))
        self.assertIn("not confirmation of malicious activity", results[4]["explanation"])
        self.assertEqual(results[3]["normalized_registrable_domain"], "example.co.uk")
        self.assertIsNone(results[0]["transformer_diagnostic"])

    def test_transformer_diagnostics_are_opt_in_and_do_not_change_labels(self) -> None:
        predictor = self.predictor()
        model_diagnostic = {
            "predicted_class": 1,
            "predicted_label": "PHISHING",
            "confidence_score": 0.99,
        }
        with patch.object(
            predictor.transformer,
            "predict_batch",
            return_value=[model_diagnostic],
        ) as transformer_predict:
            result = predictor.predict(
                "https://google.com",
                include_transformer_diagnostics=True,
            )
        transformer_predict.assert_called_once_with(["https://google.com"])
        self.assertEqual(result["predicted_class"], 0)
        self.assertEqual(result["label"], "NORMAL")
        self.assertEqual(
            result["transformer_diagnostic"]["predicted_class"], 1
        )

    def test_domain_cache_hit_skips_public_suffix_parsing(self) -> None:
        cache_path = self.root / "tranco-cache.json"
        initial = load_tranco_registrable_domains(
            self.tranco_path, cache_path=cache_path
        )
        self.assertTrue(cache_path.is_file())
        with patch(
            "inference.predict._domains_for_url",
            side_effect=AssertionError("cache hit must not parse the PSL"),
        ):
            cached = load_tranco_registrable_domains(
                self.tranco_path, cache_path=cache_path
            )
        self.assertEqual(cached, initial)

    def test_corrupt_domain_cache_is_logged_and_rebuilt(self) -> None:
        cache_path = self.root / "tranco-cache.json"
        cache_path.write_text("{invalid", encoding="utf-8")
        with self.assertLogs("inference.predict", level="WARNING"):
            domains = load_tranco_registrable_domains(
                self.tranco_path, cache_path=cache_path
            )
        self.assertEqual(domains, {"google.com", "github.com", "example.co.uk"})
        self.assertEqual(
            json.loads(cache_path.read_text(encoding="utf-8"))["domain_count"],
            len(domains),
        )

    def test_non_ascii_cache_entry_is_logged_and_rebuilt(self) -> None:
        cache_path = self.root / "tranco-cache.json"
        load_tranco_registrable_domains(self.tranco_path, cache_path=cache_path)
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        cache["registrable_domains"][-1] = "évil.com"
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
        with self.assertLogs("inference.predict", level="WARNING"):
            domains = load_tranco_registrable_domains(
                self.tranco_path, cache_path=cache_path
            )
        self.assertEqual(domains, {"google.com", "github.com", "example.co.uk"})

    def test_domain_cache_write_failure_is_logged_without_blocking_lookup(self) -> None:
        cache_parent = self.root / "not-a-directory"
        cache_parent.write_text("blocking cache directory creation", encoding="utf-8")
        cache_path = cache_parent / "tranco-cache.json"
        with self.assertLogs("inference.predict", level="WARNING") as logs:
            domains = load_tranco_registrable_domains(
                self.tranco_path, cache_path=cache_path
            )
        self.assertIn("google.com", domains)
        self.assertTrue(any("Cannot write Tranco domain cache" in row for row in logs.output))

    def test_domain_cache_is_rebuilt_when_source_hash_changes(self) -> None:
        cache_path = self.root / "tranco-cache.json"
        load_tranco_registrable_domains(self.tranco_path, cache_path=cache_path)
        self.tranco_path.write_text(
            "1,other.org\n2,github.com\n", encoding="utf-8"
        )
        digest = hashlib.sha256(self.tranco_path.read_bytes()).hexdigest()
        self.tranco_path.with_name("source_metadata.json").write_text(
            json.dumps({"sha256": digest}), encoding="utf-8"
        )
        with self.assertLogs("inference.predict", level="WARNING"):
            domains = load_tranco_registrable_domains(
                self.tranco_path, cache_path=cache_path
            )
        self.assertEqual(domains, {"other.org", "github.com"})

    def test_model_checkpoint_is_deserialized_once(self) -> None:
        with patch("inference.predict.torch.load", wraps=torch.load) as load:
            self.predictor()
        self.assertEqual(load.call_count, 1)

    def test_empty_invalid_and_non_url_inputs_are_explicit(self) -> None:
        predictor = self.predictor()
        self.assertEqual(predictor.predict_batch([]), [])
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            predictor.predict("")
        with self.assertRaisesRegex(ValueError, "Invalid URL"):
            predictor.predict("not-a-url")
        with self.assertRaisesRegex(TypeError, "collection of URLs"):
            predictor.predict_batch("https://google.com")

    def test_missing_model_fails_clearly(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "Required model file not found"):
            TrancoURLPredictor(
                self.root / "missing.pt",
                self.tokenizer_path,
                self.summary_path,
                self.tranco_path,
                device="cpu",
            )

    def test_tampered_tranco_snapshot_fails_clearly(self) -> None:
        predictor = self.predictor()
        self.tranco_path.write_text("1,other.com\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "source hash does not match"):
            TrancoURLPredictor(
                self.checkpoint_path,
                self.tokenizer_path,
                self.summary_path,
                self.tranco_path,
                device="cpu",
            )


if __name__ == "__main__":
    unittest.main()
