"""Load processed URL CSV files as PyTorch datasets."""

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from tokenizer.url_tokenizer import URLTokenizer


class URLDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        csv_path: str | Path,
        tokenizer: URLTokenizer,
        *,
        dynamic_padding: bool = False,
    ) -> None:
        self.csv_path = Path(csv_path)
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"Processed dataset does not exist: {self.csv_path}")
        self.records = pd.read_csv(
            self.csv_path,
            usecols=["url", "label"],
            dtype={"url": str, "label": str},
            keep_default_na=False,
        )
        missing_columns = {"url", "label"} - set(self.records.columns)
        if missing_columns:
            raise ValueError(
                f"Processed dataset is missing columns: {', '.join(sorted(missing_columns))}"
            )
        if self.records["url"].eq("").any():
            raise ValueError("Processed dataset contains empty URLs")
        labels = self.records["label"]
        if not labels.isin({"0", "1"}).all():
            raise ValueError("Processed dataset labels must be 0 or 1")
        self._labels = labels.astype("int64").tolist()
        self._urls = self.records["url"].tolist()
        self.tokenizer = tokenizer
        self.dynamic_padding = dynamic_padding

    def __len__(self) -> int:
        return len(self._urls)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer.encode(
            self._urls[index], padding=not self.dynamic_padding
        )
        return {
            "input_ids": torch.tensor(encoded["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(
                encoded["attention_mask"], dtype=torch.long
            ),
            "labels": torch.tensor(self._labels[index], dtype=torch.long),
        }
