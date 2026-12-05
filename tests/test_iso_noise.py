import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helper"))
import iso_noise


def test_noise_variance_depends_on_signal():
    rng = np.random.default_rng(513)
    signal = np.repeat([0.0, 0.5], 200_000)
    profile = {"shot_coefficient": 0.002, "read_variance": 0.0001}
    residual = iso_noise.add_profile_noise(signal, profile, rng) - signal
    assert np.var(residual[:200_000]) == pytest.approx(0.0001, rel=0.02)
    assert np.var(residual[200_000:]) == pytest.approx(0.0011, rel=0.02)


def test_negative_noise_parameters_are_rejected():
    with pytest.raises(ValueError, match="nonnegative"):
        iso_noise.add_profile_noise(np.zeros(4), {
            "shot_coefficient": -1, "read_variance": 1,
        }, np.random.default_rng(1))


def test_burst_fit_recovers_synthetic_noise(monkeypatch):
    rng = np.random.default_rng(3)
    signal = rng.uniform(0.05, 0.9, (4, 100, 100))
    profile = {"shot_coefficient": 0.002, "read_variance": 0.0001}
    frames = [iso_noise.add_profile_noise(signal, profile, rng) for _ in range(4)]
    metadata = [(200, 200), np.array([[0, 1], [1, 2]]), np.zeros((2, 2)), 1.0]
    monkeypatch.setattr(iso_noise, "_read_calibration_samples",
                        lambda path, fraction: (frames[path], *metadata))
    fitted = iso_noise.fit_burst_noise(range(4))
    assert fitted["shot_coefficient"] == pytest.approx(0.002, rel=0.1)
    assert fitted["read_variance"] == pytest.approx(0.0001, abs=0.0001)


def test_burst_fit_rejects_mismatched_raw_metadata(monkeypatch):
    def read_frame(path, fraction):
        return (np.ones((4, 20, 20)), (200, 200 + path),
                np.array([[0, 1], [1, 2]]), np.zeros((2, 2)), 1.0)

    monkeypatch.setattr(iso_noise, "_read_calibration_samples", read_frame)
    with pytest.raises(ValueError, match="incompatible RAW"):
        iso_noise.fit_burst_noise(range(4))


def test_profiled_training_pairs_are_reproducible():
    path = Path(__file__).resolve().parents[1] / "02_main.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = next("".join(cell["source"]) for cell in notebook["cells"]
                  if "class PoissonGaussianPatchDataset" in "".join(cell["source"]))
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    namespace = {
        "Dataset": Dataset, "np": np, "torch": torch, "PATCH_SIZE": 16, "TRAIN_SEED": 513,
        "WHITE_BALANCE_ARRAY": np.ones(3), "EXPOSURE_LEVELS": (1.0,),
        "VISIBLE_CFA_PATTERN": (("R", "G"), ("G", "B")),
        "make_synthetic_clean_patch": lambda rng, size: np.full((size, size, 3), 0.3),
        "utils": SimpleNamespace(malvar_he_cutler_demosaic=lambda mosaic, pattern:
                                 np.repeat(mosaic[..., None], 3, axis=2)),
    }
    exec(compile(tree, str(path), "exec"), namespace)
    dataset = namespace["PoissonGaussianPatchDataset"](
        pairCount=2, seed=10, noiseProfiles={
            160: {"shot_coefficient": 0.001, "read_variance": 0.0001},
        },
    )
    noisy, clean = dataset[0]
    assert noisy.shape == clean.shape == (3, 16, 16)
    assert torch.equal(noisy, dataset[0][0])
    assert not torch.equal(noisy, clean)
    assert not torch.equal(noisy, dataset[1][0])


def test_crop_selection_respects_spatial_holdout():
    path = Path(__file__).resolve().parents[1] / "02_main.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = next("".join(cell["source"]) for cell in notebook["cells"]
                  if "def select_burst_crops" in "".join(cell["source"]))
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "select_burst_crops"]
    mosaic = np.tile(np.linspace(0, 1, 64), (16, 1))
    namespace = {"np": np, "load_normalized_mosaic": lambda path:
                 (mosaic, np.zeros_like(mosaic, dtype=bool), None)}
    exec(compile(tree, str(path), "exec"), namespace)
    crops = namespace["select_burst_crops"](["frame"], 8, 3, minColumn=32)
    assert len(crops) == 3
    assert all(left >= 32 for _, left in crops)
