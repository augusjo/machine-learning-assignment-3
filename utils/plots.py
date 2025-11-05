# utils/plots.py
import matplotlib.pyplot as plt
from pathlib import Path

def plot_and_save_loss(history, out_dir, title="Training vs Validation Loss"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "loss.png"

    plt.figure()
    plt.plot(history.history["loss"], label="Train Loss")
    if "val_loss" in history.history:
        plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.show()