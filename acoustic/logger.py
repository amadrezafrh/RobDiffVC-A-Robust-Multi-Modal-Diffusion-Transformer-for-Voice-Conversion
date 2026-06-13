from __future__ import annotations
from pathlib import Path

class TempLogger:
    """
    Simple column-aligned file logger writing to checkpoint_dir/temp_logs.
    Creates headers on first write. Two files: train.log and validation.log
    """
    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.train_file = self.base_dir / "train.log"
        self.val_file = self.base_dir / "validation.log"
        # Headers if missing
        if not self.train_file.exists():
            self.train_file.write_text(f"{'EPOCH':<5} {'STEP':<8} {'TRAIN_LOSS':<12} {'LR':<12}\n")
        if not self.val_file.exists():
            self.val_file.write_text(f"{'EPOCH':<5} {'STEP':<8} {'VAL_LOSS':<12} {'LR':<12}\n")

    def log_train(self, epoch: int, step: int, loss: float, lr: float):
        line = f"{epoch:<5d} {step:<8d} {loss:<12.3f} {lr:<12.2e}\n"
        with self.train_file.open("a") as f:
            f.write(line)

    def log_val(self, epoch: int, step: int, val_loss: float, lr: float):
        line = f"{epoch:<5d} {step:<8d} {val_loss:<12.3f} {lr:<12.2e}\n"
        with self.val_file.open("a") as f:
            f.write(line)