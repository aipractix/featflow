"""Smoke test with temporary synthetic data. No model download."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from featflow.metric import MetricModel


def main():
    rng = np.random.default_rng(42)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for split in ("train", "valid"):
            for label in range(4):
                folder = root / split / f"{split}-{label}"
                folder.mkdir(parents=True)
                for i in range(4):
                    image = rng.integers(0, 32, (32, 64, 3), dtype=np.uint8)
                    image[:, label * 16:(label + 1) * 16] += 180
                    Image.fromarray(image).save(folder / f"{i}.png")
        model = MetricModel(train=str(root / "train"), valid=str(root / "valid"),
                            output=str(root / "run"), device="cpu", backbone="tiny",
                            imgsz=(32, 64), embedding_size=16, batch=8, epochs=1,
                            amp=False, workers=0, val_pairs=50)
        model.train()
        gallery = model.gallery(root / "valid", root / "gallery.npz")
        print(model.search(root / "valid/valid-0/0.png", gallery, topk=2))


if __name__ == "__main__":
    main()
