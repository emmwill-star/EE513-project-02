import ast
import importlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from scipy.ndimage import gaussian_filter


@pytest.fixture
def detection_module():
    path = Path(__file__).resolve().parents[1] / "helper" / "detection.py"
    spec = importlib.util.spec_from_file_location("project2_detection", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prediction(boxes, labels):
    return {
        "boxes": np.array(boxes, dtype=float).reshape(-1, 4),
        "labels": np.array(labels),
        "scores": np.full(len(labels), 0.8),
    }


def test_single_scene_stage_removals_keep_all_other_stages():
    notebookPath = Path(__file__).resolve().parents[1] / "deliverable_3.ipynb"
    notebook = json.loads(notebookPath.read_text(encoding="utf-8"))
    source = next(cell["source"] for cell in notebook["cells"]
                  if cell["id"] == "single-scene-stage-ablation")
    tree = ast.parse("".join(source))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    calls = []
    sharpenDomains = []

    class Capture:
        def __init__(self, path):
            self.image = np.zeros((8, 8, 3))
            self.domain = "linear_camera_rgb"
            self.stages = []
            calls.append(self.stages)

        def __getattr__(self, name):
            def apply_stage(*args, **kwargs):
                self.stages.append(name)
                if name == "color_correct":
                    self.domain = "linear_srgb"
                elif name == "tone_curve":
                    assert self.domain == "linear_srgb"
                    self.domain = "display_rgb"
                elif name == "sharpen":
                    sharpenDomains.append(self.domain)
                return self
            return apply_stage

    class Raw:
        sizes = SimpleNamespace(flip=6)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def encode_camera_channels(image):
        calls[-1].append("tone_curve")
        return image

    rotations = []
    scores = iter([np.array([0.6, 0.8])] * 4 + [np.array([])])
    context = {
        "rawpy": SimpleNamespace(imread=lambda path: Raw()),
        "utils": SimpleNamespace(classicImagePipeline=Capture),
        "psu": SimpleNamespace(linear_to_srgb=encode_camera_channels),
        "RAW_FLIP_ROTATIONS": {6: 3},
        "DETECTION_FLAT": "flat.DNG",
        "DETECTION_WB": np.ones(3),
        "DETECTION_MATRIX": np.eye(3),
        "DETECTION_ILLUMINANT": np.array([0.34567, 0.35850]),
        "raw_detector_image": lambda image, rotation: rotations.append(rotation) or image,
        "predict_detection_image": lambda image: {"scores": next(scores)},
    }
    exec(compile(tree, str(notebookPath), "exec"), context)
    rows = context["compare_detector_stage_removals"]("IMG_0431.DNG")
    assert [row["variant"] for row in rows] == [
        "full", "no_denoise", "no_color", "no_tone", "no_sharpen",
    ]
    baseline = calls[0]
    for stages, omitted in zip(calls[1:], [
        "denoise", "color_correct", "tone_curve", "sharpen",
    ]):
        assert stages == [stage for stage in baseline if stage != omitted]
    assert rotations == [3] * 5
    assert sharpenDomains == ["display_rgb", "display_rgb", "display_rgb", "linear_srgb"]
    for row in rows[:4]:
        assert row["count"] == 2
        assert row["mean_confidence"] == pytest.approx(0.7)
    assert rows[-1] == {"variant": "no_sharpen", "count": 0, "mean_confidence": None}


@pytest.fixture
def stage_subset_namespace():
    notebookPath = Path(__file__).resolve().parents[1] / "deliverable_3.ipynb"
    notebook = json.loads(notebookPath.read_text(encoding="utf-8"))
    source = next(cell["source"] for cell in notebook["cells"]
                  if cell["id"] == "single-scene-stage-ablation")
    tree = ast.parse("".join(source))
    tree.body = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef)
                 and node.name == "compare_detector_scene_subset"]
    context = {"np": np}
    exec(compile(tree, str(notebookPath), "exec"), context)
    return context


def test_stage_subset_sorts_limits_and_averages_per_image(stage_subset_namespace):
    calls = []

    def compare_scene(path):
        calls.append(path.name)
        first = path.name == "a.DNG"
        return [
            {"variant": "full", "count": 4 if first else 1,
             "mean_confidence": 0.6 if first else 0.9},
            {"variant": "no_denoise", "count": 0 if first else 2,
             "mean_confidence": None if first else 0.8},
            {"variant": "no_color", "count": 0, "mean_confidence": None},
        ]

    stage_subset_namespace["compare_detector_stage_removals"] = compare_scene
    pairs = [(Path(name), None) for name in ("c.DNG", "b.DNG", "a.DNG")]
    summary, perScene = stage_subset_namespace["compare_detector_scene_subset"](pairs, 2)
    assert calls == ["a.DNG", "b.DNG"]
    assert len(perScene) == 6
    assert summary[0]["mean_count"] == 2.5
    assert summary[0]["mean_confidence"] == pytest.approx(0.75)
    assert summary[0]["confidence_std"] == pytest.approx(0.21213203435596426)
    assert summary[1] == {
        "variant": "no_denoise", "mean_count": 1.0, "mean_confidence": 0.8,
        "confidence_std": None,
    }
    assert summary[2] == {
        "variant": "no_color", "mean_count": 0.0, "mean_confidence": None,
        "confidence_std": None,
    }


@pytest.mark.parametrize("sceneCount", [0, -1, 3, True, 1.5])
def test_stage_subset_rejects_invalid_count(stage_subset_namespace, sceneCount):
    with pytest.raises(ValueError, match="[Ss]cene count"):
        stage_subset_namespace["compare_detector_scene_subset"](
            [(Path("a.DNG"), None), (Path("b.DNG"), None)], sceneCount,
        )


def load_detection_functions():
    notebookPath = Path(__file__).resolve().parents[1] / "deliverable_3.ipynb"
    notebook = json.loads(notebookPath.read_text(encoding="utf-8"))
    source = next(cell["source"] for cell in notebook["cells"]
                  if cell["id"] == "detection-results")
    tree = ast.parse("".join(source), filename=str(notebookPath))
    tree.body = [node for node in tree.body
                 if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
    context = {"Path": Path, "pd": pd, "np": np, "plt": plt, "Image": Image}
    exec(compile(tree, str(notebookPath), "exec"), context)
    return context


def test_pairing_is_case_insensitive_and_rejects_missing_or_duplicate_files(
    detection_module, tmp_path, monkeypatch,
):
    (tmp_path / "IMG_1.DNG").touch()
    (tmp_path / "img_1.HeIc").touch()
    assert len(detection_module.find_capture_pairs(tmp_path)) == 1

    (tmp_path / "IMG_2.dng").touch()
    (tmp_path / "IMG_2.jpg").touch()
    with pytest.raises(ValueError, match="Missing"):
        detection_module.find_capture_pairs(tmp_path)
    (tmp_path / "IMG_2.heic").touch()
    duplicate = tmp_path / "IMG_2.heic"
    monkeypatch.setattr(Path, "iterdir", lambda self: iter([duplicate, duplicate]))
    with pytest.raises(ValueError, match="Multiple"):
        detection_module.find_capture_pairs(tmp_path)


def test_agreement_matches_class_and_iou_once(detection_module):
    phone = prediction([[0, 0, 10, 10], [20, 20, 30, 30]], [1, 2])
    output = prediction(
        [[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]],
        [1, 1, 1],
    )
    result = detection_module.compare_detections(phone, output, iouThreshold=0.5)
    assert result == {
        "matched": 1,
        "phone_only": 1,
        "candidate_only": 2,
        "fraction_phone_matched": 0.5,
        "fraction_candidate_matched": 1 / 3,
        "mean_matched_iou": 1.0,
    }


def test_agreement_empty_and_invalid_boxes(detection_module):
    empty = prediction([], [])
    output = prediction([[0, 0, 4, 4]], [1])
    result = detection_module.compare_detections(empty, output)
    assert result["fraction_phone_matched"] is None
    assert result["fraction_candidate_matched"] == 0
    assert result["mean_matched_iou"] is None

    with pytest.raises(ValueError, match="positive"):
        detection_module.compare_detections(output, prediction([[1, 1, 1, 4]], [1]))


def test_tiled_denoising_preserves_context_and_global_padding(detection_module):
    image = np.random.default_rng(42).random((257, 323, 3), dtype=np.float32)

    def denoise(tile):
        return gaussian_filter(tile, sigma=(2, 2, 0), mode="reflect")

    padded = np.pad(image, ((0, 7), (0, 5), (0, 0)), mode="reflect")
    expected = denoise(padded)[:257, :323]
    actual = detection_module.denoise_tiled(image, denoise, tileSize=128)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="halo"):
        detection_module.denoise_tiled(image, denoise, halo=8)


def test_class_count_comparison_handles_counts_and_empty_scenes(detection_module):
    result = detection_module.compare_class_counts([1, 1, 2], [1, 3])
    assert result == {
        "count_difference_vs_phone": -1,
        "class_count_difference": 3,
        "classes_in_both": 1,
        "class_presence_jaccard": 1 / 3,
    }
    assert detection_module.compare_class_counts([], [])["class_presence_jaccard"] is None


def test_batch_summarizes_unaligned_scene_results(detection_module):
    context = load_detection_functions()
    context["detection"] = detection_module
    runBatch = context["run_detection_batch"]
    pairs = [(Path("a.DNG"), Path("a.HEIC")), (Path("b.DNG"), Path("b.HEIC"))]
    with pytest.raises(ValueError, match="No paired"):
        runBatch([])

    def prepare_scene(raw, phone):
        return {"name": raw.stem}, 0.1

    def evaluate_scene(name, images):
        rows = [
            {"scene": name, "path": "phone", "count": 1,
             "mean_confidence": 0.7 if name == "a" else None},
            {"scene": name, "path": "classic", "count": 1, "mean_confidence": 0.8,
             "count_difference_vs_phone": 0, "class_count_difference": 0,
             "classes_in_both": 1, "class_presence_jaccard": 1},
            {"scene": name, "path": "minimal", "count": 0, "mean_confidence": None,
             "count_difference_vs_phone": -1, "class_count_difference": 1,
             "classes_in_both": 0, "class_presence_jaccard": 0},
        ]
        return rows, {"phone": prediction([[0, 0, 4, 4]], [1]),
                      "minimal": prediction([], []),
                      "classic": prediction([[0, 0, 4, 4]], [1])}

    context.update(prepare_detection_scene=prepare_scene, evaluate_detection_scene=evaluate_scene,
                   weights=SimpleNamespace(meta={"categories": ["background", "object"]}))
    shownScenes = []
    context["show_detections"] = lambda name, images, predictions: shownScenes.append(name)
    results, classes, boxes = runBatch(pairs, showImages=True)
    summary = context["summarize_detection_results"](results).set_index("path")
    assert len(results) == 6 and len(boxes) == 4 and len(classes) == 2
    assert classes["minimal_count"].eq(0).all()
    assert summary.loc["classic", "class_presence_jaccard_mean"] == 1
    assert summary.loc["phone", "mean_confidence_count"] == 1
    assert results["minimal_full_frame_clipped_fraction"].eq(0.1).all()
    assert shownScenes == ["a", "b"]


def test_detection_plot_scales_boxes_and_labels(monkeypatch):
    context = load_detection_functions()
    context["weights"] = SimpleNamespace(meta={"categories": ["background", "object"]})
    monkeypatch.setattr(plt, "show", lambda: None)
    images = {"phone": Image.new("RGB", (2400, 1200)), "minimal": Image.new("RGB", (12, 6))}
    predictions = {"phone": prediction([[100, 50, 400, 200]], [1]),
                   "minimal": prediction([], [])}
    figure = context["show_detections"]("scene", images, predictions)
    box = figure.axes[0].patches[0]
    assert box.get_xy() == (50, 25)
    assert box.get_width() == 150 and box.get_height() == 75
    assert figure.axes[0].texts[0].get_text() == "object 0.80"
    assert len(figure.axes[1].patches) == 0


def test_notebook_compares_empty_and_different_classes_without_alignment(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "helper"))
    notebook = json.loads((root / "deliverable_3.ipynb").read_text(encoding="utf-8"))
    source = next(cell["source"] for cell in notebook["cells"] if cell["id"] == "9ca1890f")
    context = {"np": np, "Path": Path, "Image": Image, "importlib": importlib}
    exec(compile("".join(source), "detection notebook", "exec"), context)
    context["predict_detection_image"] = lambda image: prediction([], [])
    rows, _ = context["evaluate_detection_scene"](
        "a", {"phone": None, "minimal": None, "classic": None},
    )
    assert len(rows) == 3
    assert all(row["mean_confidence"] is None for row in rows)
    assert rows[1]["class_presence_jaccard"] is None
