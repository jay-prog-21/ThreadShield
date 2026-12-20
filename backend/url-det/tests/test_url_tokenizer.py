import json
import tempfile
import unittest
from pathlib import Path

from tokenizer.url_tokenizer import URLTokenizer


class URLTokenizerTests(unittest.TestCase):
    def test_round_trip_including_unicode_and_special_url_characters(self) -> None:
        tokenizer = URLTokenizer(max_length=64)
        url = "https://例.example/a?x=1&y=%2F#frag"
        encoded = tokenizer.encode(url, padding=False)
        self.assertEqual(encoded["input_ids"][0], URLTokenizer.CLS_TOKEN_ID)
        self.assertEqual(encoded["input_ids"][-1], URLTokenizer.SEP_TOKEN_ID)
        self.assertEqual(tokenizer.decode(encoded["input_ids"]), url)
        self.assertEqual(
            tokenizer.decode(encoded["input_ids"], skip_special_tokens=False),
            f"<cls>{url}<sep>",
        )

    def test_padding_and_truncation_preserve_special_tokens_and_mask(self) -> None:
        tokenizer = URLTokenizer(max_length=6)
        encoded = tokenizer.encode("https://example.test/long-path")
        self.assertEqual(len(encoded["input_ids"]), 6)
        self.assertEqual(encoded["input_ids"][0], URLTokenizer.CLS_TOKEN_ID)
        self.assertEqual(encoded["input_ids"][-1], URLTokenizer.SEP_TOKEN_ID)
        self.assertEqual(encoded["attention_mask"], [1, 1, 1, 1, 1, 1])

        short = tokenizer.encode("x")
        self.assertEqual(short["attention_mask"], [1, 1, 1, 0, 0, 0])
        self.assertEqual(short["input_ids"][-3:], [0, 0, 0])

    def test_unpaired_surrogate_is_encoded_safely(self) -> None:
        tokenizer = URLTokenizer(max_length=64)
        encoded = tokenizer.encode("https://example.test/\ud800", padding=False)
        self.assertTrue(tokenizer.decode(encoded["input_ids"]).endswith("?"))

    def test_config_round_trip(self) -> None:
        tokenizer = URLTokenizer(max_length=19)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save_config(path)
            self.assertEqual(URLTokenizer.from_config(path).get_config(), tokenizer.get_config())
            self.assertEqual(json.loads(path.read_text())["max_length"], 19)

    def test_invalid_length_and_untruncated_input_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            URLTokenizer(max_length=1)
        with self.assertRaises(ValueError):
            URLTokenizer(max_length=3).encode("long", truncation=False)


if __name__ == "__main__":
    unittest.main()
