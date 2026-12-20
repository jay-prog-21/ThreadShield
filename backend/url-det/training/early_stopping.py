"""Validation-metric early stopping."""


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        if patience < 1:
            raise ValueError("patience must be at least 1")
        if min_delta < 0:
            raise ValueError("min_delta cannot be negative")
        self.patience = patience
        self.min_delta = min_delta
        self.best_score: float | None = None
        self.bad_epochs = 0

    def update(self, score: float) -> tuple[bool, bool]:
        """Return (improved, should_stop) for a score where larger is better."""
        if self.best_score is None or score > self.best_score + self.min_delta:
            self.best_score = score
            self.bad_epochs = 0
            return True, False
        self.bad_epochs += 1
        return False, self.bad_epochs >= self.patience

    def state_dict(self) -> dict[str, float | int | None]:
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "best_score": self.best_score,
            "bad_epochs": self.bad_epochs,
        }

    def load_state_dict(self, state: dict[str, float | int | None]) -> None:
        self.best_score = state["best_score"]
        self.bad_epochs = int(state["bad_epochs"])
