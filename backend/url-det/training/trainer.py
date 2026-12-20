"""Memory-conscious training for the randomly initialized URL Transformer."""

import json
import os
import random
import resource
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from dataset.dataset_loader import URLDataset
from evaluation.metrics import binary_metrics
from model.config import ModelConfig
from model.transformer_classifier import TransformerURLClassifier
from tokenizer.url_tokenizer import URLTokenizer
from training.early_stopping import EarlyStopping


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    batch_size: int = 32
    epochs: int = 20
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    gradient_clip_norm: float = 1.0
    patience: int = 4
    min_delta: float = 0.0
    num_workers: int = 0
    device: str = "auto"
    use_class_weights: bool = True

    def __post_init__(self) -> None:
        if self.batch_size < 1 or self.epochs < 1:
            raise ValueError("batch_size and epochs must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative")
        if self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive")
        if self.num_workers < 0 or self.device not in {"auto", "cpu", "mps"}:
            raise ValueError("num_workers must be non-negative and device auto, cpu, or mps")


def choose_device(requested: str = "auto") -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available in this PyTorch runtime")
        return torch.device("mps")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def _collate_trimmed(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {
        "input_ids": pad_sequence(
            [item["input_ids"] for item in batch],
            batch_first=True,
            padding_value=URLTokenizer.PAD_TOKEN_ID,
        ),
        "attention_mask": pad_sequence(
            [item["attention_mask"] for item in batch],
            batch_first=True,
            padding_value=0,
        ),
        "labels": torch.stack([item["labels"] for item in batch]),
    }


def _data_loader(
    dataset: URLDataset,
    config: TrainingConfig,
    *,
    shuffle: bool,
    generator: torch.Generator | None = None,
) -> DataLoader[dict[str, torch.Tensor]]:
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=False,
        persistent_workers=False,
        collate_fn=_collate_trimmed,
        generator=generator,
    )


def _cpu_model_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu() for name, value in model.state_dict().items()}


def save_checkpoint(
    path: str | Path,
    *,
    model: TransformerURLClassifier,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    epoch: int,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    history: list[dict[str, Any]] | None = None,
    best_f1: float | None = None,
    best_loss: float | None = None,
    early_stopping: EarlyStopping | None = None,
    data_loader_generator: torch.Generator | None = None,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".tmp")
    checkpoint: dict[str, Any] = {
        "model_state_dict": _cpu_model_state(model),
        "model_config": model_config.to_dict(),
        "training_config": asdict(training_config),
        "epoch": epoch,
        "best_f1": best_f1,
        "best_loss": best_loss,
        "history": history or [],
        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": list(random.getstate()[1]),
        "python_rng_version": random.getstate()[0],
        "python_rng_gauss": random.getstate()[2],
        "numpy_rng_state": np.random.get_state()[1].tolist(),
        "numpy_rng_name": np.random.get_state()[0],
        "numpy_rng_position": int(np.random.get_state()[2]),
        "numpy_rng_has_gauss": int(np.random.get_state()[3]),
        "numpy_rng_cached_gaussian": float(np.random.get_state()[4]),
    }
    if data_loader_generator is not None:
        checkpoint["data_loader_rng_state"] = data_loader_generator.get_state()
    if torch.backends.mps.is_available():
        checkpoint["mps_rng_state"] = torch.mps.get_rng_state()
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()
    if early_stopping is not None:
        checkpoint["early_stopping_state_dict"] = early_stopping.state_dict()
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, destination)


def load_checkpoint(
    path: str | Path,
    model: TransformerURLClassifier,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = False,
    data_loader_generator: torch.Generator | None = None,
) -> dict[str, Any]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    expected_config = model.config.to_dict()
    if checkpoint.get("model_config") != expected_config:
        raise ValueError("Checkpoint model configuration does not match the model")
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if restore_rng:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        random.setstate(
            (
                int(checkpoint["python_rng_version"]),
                tuple(checkpoint["python_rng_state"]),
                checkpoint["python_rng_gauss"],
            )
        )
        np.random.set_state(
            (
                checkpoint["numpy_rng_name"],
                np.asarray(checkpoint["numpy_rng_state"], dtype=np.uint32),
                int(checkpoint["numpy_rng_position"]),
                int(checkpoint["numpy_rng_has_gauss"]),
                float(checkpoint["numpy_rng_cached_gaussian"]),
            )
        )
        if data_loader_generator is not None and "data_loader_rng_state" in checkpoint:
            data_loader_generator.set_state(checkpoint["data_loader_rng_state"].cpu())
        if (
            torch.backends.mps.is_available()
            and checkpoint.get("mps_rng_state") is not None
        ):
            torch.mps.set_rng_state(checkpoint["mps_rng_state"].cpu())
    return checkpoint


def _train_epoch(
    model: TransformerURLClassifier,
    data_loader: DataLoader[dict[str, torch.Tensor]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    gradient_clip_norm: float,
) -> tuple[float, float]:
    model.train()
    loss_total = 0.0
    correct = 0
    samples = 0
    for batch in data_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss encountered")
        loss.backward()
        gradient_norm = clip_grad_norm_(model.parameters(), gradient_clip_norm)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError("Non-finite gradient norm encountered")
        optimizer.step()
        batch_size = labels.size(0)
        loss_total += float(loss.detach()) * batch_size
        correct += int((logits.argmax(dim=1) == labels).sum())
        samples += batch_size
    return loss_total / samples, correct / samples


def predict_probabilities(
    model: TransformerURLClassifier,
    data_loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
) -> tuple[list[int], list[float]]:
    model.eval()
    labels: list[int] = []
    probabilities: list[float] = []
    with torch.inference_mode():
        for batch in data_loader:
            logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
            labels.extend(batch["labels"].tolist())
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
    return labels, probabilities


def _evaluate_epoch(
    model: TransformerURLClassifier,
    data_loader: DataLoader[dict[str, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[list[int], list[float], float]:
    model.eval()
    labels: list[int] = []
    probabilities: list[float] = []
    total_loss = 0.0
    samples = 0
    with torch.inference_mode():
        for batch in data_loader:
            batch_labels = batch["labels"].to(device)
            logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
            loss = criterion(logits, batch_labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite validation loss encountered")
            batch_size = batch_labels.size(0)
            total_loss += float(loss) * batch_size
            samples += batch_size
            labels.extend(batch["labels"].tolist())
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
    return labels, probabilities, total_loss / samples


def _memory_usage(device: torch.device) -> dict[str, int | None]:
    if device.type == "mps":
        return {
            "mps_allocated_bytes": int(torch.mps.current_allocated_memory()),
            "mps_driver_allocated_bytes": int(torch.mps.driver_allocated_memory()),
            "cpu_peak_rss_bytes": None,
        }
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        peak_rss *= 1
    else:
        peak_rss *= 1024
    return {
        "mps_allocated_bytes": None,
        "mps_driver_allocated_bytes": None,
        "cpu_peak_rss_bytes": int(peak_rss),
    }


def _is_mps_runtime_error(error: RuntimeError) -> bool:
    message = str(error).lower()
    return "mps" in message and any(
        fragment in message
        for fragment in ("not implemented", "not supported", "out of memory", "unsupported")
    )


def _train_impl(
    train_csv: Path,
    validation_csv: Path,
    output_dir: Path,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    device: torch.device,
    resume_from: Path | None,
    fallback_reason: str | None,
) -> dict[str, Any]:
    seed_everything(training_config.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = URLTokenizer(max_length=model_config.max_sequence_length)
    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer.save_config(tokenizer_path)
    train_dataset = URLDataset(train_csv, tokenizer, dynamic_padding=True)
    validation_dataset = URLDataset(validation_csv, tokenizer, dynamic_padding=True)
    generator = torch.Generator().manual_seed(training_config.seed)
    train_loader = _data_loader(train_dataset, training_config, shuffle=True, generator=generator)
    validation_loader = _data_loader(validation_dataset, training_config, shuffle=False)

    model = TransformerURLClassifier(model_config).to(device)
    train_labels = np.asarray(train_dataset._labels, dtype=np.int64)
    class_counts = np.bincount(train_labels, minlength=2)
    if (class_counts == 0).any():
        raise ValueError("Training split must contain both classes")
    class_weights = (
        len(train_labels) / (2.0 * class_counts)
        if training_config.use_class_weights
        else np.ones(2, dtype=np.float32)
    )
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )
    early_stopping = EarlyStopping(training_config.patience, training_config.min_delta)
    history: list[dict[str, Any]] = []
    start_epoch = 0
    best_f1 = -1.0
    best_loss = float("inf")
    if resume_from is not None:
        checkpoint = load_checkpoint(
            resume_from,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            map_location=device,
            restore_rng=True,
            data_loader_generator=generator,
        )
        start_epoch = int(checkpoint["epoch"])
        history = list(checkpoint.get("history", []))
        best_f1 = float(checkpoint.get("best_f1", -1.0))
        best_loss = float(checkpoint.get("best_loss", float("inf")))
        best_checkpoint = output_dir / "best.pt"
        if best_checkpoint.is_file():
            best_state = torch.load(best_checkpoint, map_location=device, weights_only=True)
            best_f1 = max(best_f1, float(best_state.get("best_f1", best_f1)))
            best_loss = min(best_loss, float(best_state.get("best_loss", best_loss)))
        early_stopping_state = checkpoint.get("early_stopping_state_dict")
        if early_stopping_state:
            early_stopping.load_state_dict(early_stopping_state)

    for epoch in range(start_epoch, training_config.epochs):
        epoch_started = time.monotonic()
        train_loss, train_accuracy = _train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            training_config.gradient_clip_norm,
        )
        validation_labels, validation_probabilities, validation_loss = _evaluate_epoch(
            model, validation_loader, criterion, device
        )
        validation_metrics = binary_metrics(validation_labels, validation_probabilities)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        improved, should_stop = early_stopping.update(-validation_loss)
        if improved:
            best_f1 = validation_metrics["f1"]
            best_loss = validation_loss
            save_checkpoint(
                output_dir / "best.pt",
                model=model,
                model_config=model_config,
                training_config=training_config,
                epoch=epoch + 1,
                best_f1=best_f1,
                best_loss=best_loss,
                history=history,
            )
        scheduler.step(validation_loss)
        row = {
            "epoch": epoch + 1,
            "training_loss": train_loss,
            "training_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_precision": validation_metrics["precision"],
            "validation_recall": validation_metrics["recall"],
            "validation_f1": validation_metrics["f1"],
            "learning_rate": learning_rate,
            "epoch_seconds": time.monotonic() - epoch_started,
            "device": str(device),
            "gradient_clip_norm": training_config.gradient_clip_norm,
            **_memory_usage(device),
        }
        history.append(row)
        save_checkpoint(
            output_dir / "last.pt",
            model=model,
            model_config=model_config,
            training_config=training_config,
            epoch=epoch + 1,
            optimizer=optimizer,
            scheduler=scheduler,
            history=history,
            best_f1=best_f1,
            best_loss=best_loss,
            early_stopping=early_stopping,
            data_loader_generator=generator,
        )
        (output_dir / "training_history.json").write_text(
            json.dumps(history, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"epoch={epoch + 1} train_loss={train_loss:.4f} "
            f"val_loss={validation_loss:.4f} val_f1={validation_metrics['f1']:.4f} "
            f"val_precision={validation_metrics['precision']:.4f} "
            f"val_recall={validation_metrics['recall']:.4f} "
            f"lr={learning_rate:.2g} device={device}"
        )
        if should_stop:
            break

    if not (output_dir / "best.pt").is_file():
        raise RuntimeError("Training ended without producing a best checkpoint")
    result = {
        "best_checkpoint": str(output_dir / "best.pt"),
        "last_checkpoint": str(output_dir / "last.pt"),
        "tokenizer_config": str(tokenizer_path),
        "history_path": str(output_dir / "training_history.json"),
        "epochs_completed": len(history),
        "stopped_early": len(history) < training_config.epochs,
        "best_validation_f1": best_f1,
        "best_validation_loss": best_loss,
        "checkpoint_selection_metric": "minimum validation loss",
        "early_stopping_metric": "minimum validation loss",
        "device": str(device),
        "mps_fallback_reason": fallback_reason,
        "training_config": asdict(training_config),
        "model_config": model_config.to_dict(),
        "training_class_counts": {str(i): int(count) for i, count in enumerate(class_counts)},
        "class_weights": [float(value) for value in class_weights],
    }
    return result


def train_model(
    train_csv: str | Path,
    validation_csv: str | Path,
    output_dir: str | Path,
    *,
    model_config: ModelConfig | None = None,
    training_config: TrainingConfig | None = None,
    resume_from: str | Path | None = None,
) -> dict[str, Any]:
    """Train with MPS when available and explicitly restart on CPU for known MPS errors."""
    model_settings = model_config or ModelConfig()
    settings = training_config or TrainingConfig()
    selected_device = choose_device(settings.device)
    resume_path = Path(resume_from) if resume_from is not None else None
    destination = Path(output_dir)
    try:
        result = _train_impl(
            Path(train_csv),
            Path(validation_csv),
            destination,
            model_settings,
            settings,
            selected_device,
            resume_path,
            None,
        )
    except RuntimeError as error:
        if selected_device.type != "mps" or not _is_mps_runtime_error(error):
            raise
        diagnostic = {
            "device": "mps",
            "error_type": type(error).__name__,
            "error": str(error),
            "fallback_device": "cpu",
            "action": "restart training on CPU; no MPS result was reported as successful",
        }
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "mps_fallback.json").write_text(
            json.dumps(diagnostic, indent=2) + "\n", encoding="utf-8"
        )
        warnings.warn(
            f"MPS training failed ({error}); restarting on CPU. See "
            f"{destination / 'mps_fallback.json'}",
            RuntimeWarning,
        )
        result = _train_impl(
            Path(train_csv),
            Path(validation_csv),
            destination,
            model_settings,
            settings,
            torch.device("cpu"),
            resume_path,
            str(error),
        )
    (destination / "training_run.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result
