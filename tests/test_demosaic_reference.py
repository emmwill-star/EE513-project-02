import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

BLACK_LEVEL = 100
WHITE_LEVEL = 1000


@pytest.fixture
def utils_module(monkeypatch):
    helperPath = Path(__file__).resolve().parents[1] / "helper"
    monkeypatch.syspath_prepend(str(helperPath))
    spec = importlib.util.spec_from_file_location("project2_utils", helperPath / "utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fake_burst(utils_module, monkeypatch):
    """Serve RAW frames by path name with RGGB metadata; returns (frames, isoByPath)."""
    frames, isoByPath = {}, {}

    class RawCapture:
        raw_pattern = np.array([[0, 1], [3, 2]])
        raw_colors_visible = raw_pattern
        color_desc = b"RGBG"
        black_level_per_channel = [BLACK_LEVEL] * 4
        white_level = WHITE_LEVEL
        camera_whitebalance = [1] * 4
        sizes = SimpleNamespace(top_margin=0, left_margin=0)

        def __init__(self, path):
            self.raw_image_visible = frames[Path(path).name]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(utils_module.rawpy, "imread", RawCapture)
    monkeypatch.setattr(utils_module, "_read_camera_id", lambda path: "test camera")
    monkeypatch.setattr(utils_module, "lens_id", lambda path: {
        "lensModel": "test lens", "focalLengthMm": 5,
        "iso": isoByPath.get(Path(path).name, 100), "exposureTimeSeconds": 0.01,
    })
    return frames, isoByPath


def test_quarter_resolution_uses_each_site_and_remosaic_samples_cfa(utils_module):
    siteValues = np.array([[1.0, 2.0], [4.0, 8.0]])  # RGGB: R=1, G=2 and 4, B=8
    mosaic = np.tile(siteValues, (3, 3))[:5, :5]  # Odd size: trailing row/column dropped

    quarter = utils_module.bayer_quarter_resolution(mosaic, (("R", "G"), ("G", "B")))

    assert quarter.shape == (2, 2, 3)
    np.testing.assert_array_equal(quarter, np.broadcast_to([1.0, 3.0, 8.0], (2, 2, 3)))

    rgb = np.random.default_rng(0).random((4, 6, 3))
    sampled = utils_module.remosaic_rgb(rgb, (("B", "G"), ("G", "R")))
    np.testing.assert_array_equal(sampled[0::2, 0::2], rgb[0::2, 0::2, 2])
    np.testing.assert_array_equal(sampled[0::2, 1::2], rgb[0::2, 1::2, 1])
    np.testing.assert_array_equal(sampled[1::2, 0::2], rgb[1::2, 0::2, 1])
    np.testing.assert_array_equal(sampled[1::2, 1::2], rgb[1::2, 1::2, 0])


def test_constant_color_is_reproduced_by_both_demosaicers(utils_module):
    mosaic = np.tile([[0.2, 0.5], [0.5, 0.3]], (16, 16))  # BGGR constant color
    gains = np.array([1.0, 0.5, 2.0])

    evaluation = utils_module.evaluate_quarter_resolution_demosaic(
        mosaic, (("B", "G"), ("G", "R")), channelGains=gains, border=2,
    )

    expected = np.broadcast_to([0.3, 0.25, 0.4], (16, 16, 3))
    np.testing.assert_allclose(evaluation["reference"], expected)
    for method in ("bilinear", "mhc"):
        np.testing.assert_allclose(evaluation["outputs"][method], expected, atol=1e-12)
        assert evaluation["scores"][method]["ssim"] == pytest.approx(1.0)
        assert evaluation["scores"][method]["psnr_db"] > 200


def test_burst_summary_averages_and_estimates_temporal_noise(utils_module, fake_burst):
    frames, _ = fake_burst
    rng = np.random.default_rng(513)
    signal = np.full((64, 64), 400.0)
    fixedPattern = rng.normal(0, 20, signal.shape)  # Identical in every frame
    noiseSigmaDn = 5.0
    for index in range(16):
        frames[f"frame_{index:02d}"] = signal + fixedPattern + rng.normal(0, noiseSigmaDn, signal.shape)
    frames["frame_03"][0, 0] = WHITE_LEVEL  # Saturated in one frame only

    summary = utils_module.summarize_raw_burst([f"frame_{index:02d}" for index in range(16)])

    assert summary["frameCount"] == 16
    assert summary["saturationMask"].sum() == 1 and summary["saturationMask"][0, 0]
    assert summary["temporalNoiseDn"] == pytest.approx(noiseSigmaDn, rel=0.03)  # FPN cancels
    expectedMean = np.mean([np.minimum((frames[name] - BLACK_LEVEL) / (WHITE_LEVEL - BLACK_LEVEL), 1)
                            for name in sorted(frames)], axis=0)
    np.testing.assert_allclose(summary["meanMosaic"], expectedMean)
    np.testing.assert_array_equal(summary["visibleColors"], [["R", "G"], ["G", "B"]])


def test_burst_summary_rejects_mixed_iso_and_too_few_frames(utils_module, fake_burst):
    frames, isoByPath = fake_burst
    frames.update(a=np.full((8, 8), 500.0), b=np.full((8, 8), 500.0))
    isoByPath["b"] = 400

    with pytest.raises(ValueError, match="iso"):
        utils_module.summarize_raw_burst(["a", "b"])
    with pytest.raises(ValueError, match="at least two"):
        utils_module.summarize_raw_burst(["a"])
