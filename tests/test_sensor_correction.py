import importlib.util
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def utils_module(monkeypatch):
    helperPath = Path(__file__).resolve().parents[1] / "helper"
    monkeypatch.syspath_prepend(str(helperPath))
    spec = importlib.util.spec_from_file_location("project2_utils", helperPath / "utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_normalization_defects_and_saturation(utils_module):
    levels = np.array([[100, 200], [300, 400]])
    mosaic = np.tile(levels, (4, 4)).astype(np.uint16)
    dark = mosaic.copy()
    mosaic[0::2, 0::2] += 450
    mosaic[0::2, 1::2] += 400
    mosaic[1::2, 0::2] += 350
    mosaic[1::2, 1::2] += 300
    dark[0, 0] = 900
    dark[5, 5] = 0
    mosaic[0, 0] = 1000
    mosaic[5, 5] = 400
    mosaic[2, 4] = 1100
    mosaic[2, 3] = 190
    original = mosaic.copy()

    result = utils_module.correct_raw_sensor(
        mosaic, dark, levels, 1000, defectThresholdDN=100,
    )

    assert result["hotMask"].sum() == 1
    assert result["hotMask"][0, 0]
    assert result["lowMask"].sum() == 1
    assert result["lowMask"][5, 5]
    assert result["saturationMask"].sum() == 2
    assert result["saturationMask"][0, 0]
    assert result["saturationMask"][2, 4]
    assert result["corrected"][0, 0] == pytest.approx(0.5)
    assert result["corrected"][5, 5] == pytest.approx(0.5)
    assert result["corrected"][2, 4] == 1
    assert result["corrected"][2, 3] == pytest.approx(-10 / 800)
    np.testing.assert_array_equal(mosaic, original)


def test_neighboring_defects_are_excluded_from_replacement(utils_module):
    dark = np.full((10, 10), 100.0)
    mosaic = np.full((10, 10), 500.0)
    dark[4, 4] = 900
    dark[4, 6] = 900
    mosaic[4, 4] = 1000
    mosaic[4, 6] = 0

    result = utils_module.correct_raw_sensor(
        mosaic, dark, 100, 1000, defectThresholdDN=100,
    )

    assert result["hotMask"].sum() == 2
    assert result["corrected"][4, 4] == pytest.approx(400 / 900)
    assert result["corrected"][4, 6] == pytest.approx(400 / 900)


def test_separate_stages_match_combined_helper(utils_module):
    levels = np.array([[100, 200], [300, 400]])
    mosaic = np.tile(levels, (4, 4)).astype(np.uint16) + 200
    dark = np.tile(levels, (4, 4)).astype(np.uint16)
    dark[2, 2] = 900
    mosaic[2, 2] = 1000
    mosaic[1, 3] = 390

    blackCorrected = utils_module.subtract_black_level(mosaic, levels)
    saturation = utils_module.normalize_saturation(blackCorrected, levels, 1000)
    defects = utils_module.find_defective_pixels(dark, 100)
    corrected = utils_module.correct_defective_pixels(
        saturation["corrected"], defects["hotMask"] | defects["lowMask"],
    )
    combined = utils_module.correct_raw_sensor(
        mosaic, dark, levels, 1000, defectThresholdDN=100,
    )

    assert blackCorrected[1, 3] == -10
    assert saturation["corrected"][1, 3] == pytest.approx(-10 / 600)
    assert saturation["saturationMask"][2, 2]
    np.testing.assert_array_equal(corrected, combined["corrected"])
    np.testing.assert_array_equal(saturation["saturationMask"], combined["saturationMask"])
    np.testing.assert_array_equal(defects["hotMask"], combined["hotMask"])
    np.testing.assert_array_equal(defects["lowMask"], combined["lowMask"])


def test_standalone_defect_correction_rejects_invalid_mask(utils_module):
    with pytest.raises(ValueError, match="defectMask"):
        utils_module.correct_defective_pixels(np.zeros((4, 4)), np.ones((4, 4)))


def test_bayer_shading_corrects_each_site_independently(utils_module):
    flat = np.empty((8, 8))
    scene = np.empty_like(flat)
    response = np.array([
        [0.5, 0.6, 0.7, 0.8],
        [0.6, 0.8, 1.0, 0.9],
        [0.7, 1.0, 1.2, 1.0],
        [0.8, 0.9, 1.0, 1.1],
    ])
    for row, column in np.ndindex(2, 2):
        site = (slice(row, None, 2), slice(column, None, 2))
        siteResponse = response ** (1 + row * 2 + column)
        flat[site] = (1 + row * 2 + column) * siteResponse
        scene[site] = (0.25 + row + column) * siteResponse
    original = scene.copy()

    shadingMap = utils_module.build_bayer_shading_map(flat, roiSize=2, sigma=0)
    corrected = utils_module.correct_bayer_lens_shading(scene, shadingMap["normalizedFlat"])

    for row, column in np.ndindex(2, 2):
        site = (slice(row, None, 2), slice(column, None, 2))
        center = response[1:3, 1:3] ** (1 + row * 2 + column)
        np.testing.assert_allclose(
            corrected[site], (0.25 + row + column) * center.mean(),
        )
    assert corrected.max() > 1
    np.testing.assert_array_equal(scene, original)


def test_smoothing_does_not_mix_bayer_sites(utils_module):
    flat = np.ones((10, 10))
    flat[4, 4] = 10
    result = utils_module.build_bayer_shading_map(flat, roiSize=1, sigma=1)

    assert result["normalizedFlat"][4, 4] > result["normalizedFlat"][0, 0]
    for row, column in ((0, 1), (1, 0), (1, 1)):
        np.testing.assert_allclose(result["normalizedFlat"][row::2, column::2], 1)


@pytest.mark.parametrize(
    "flat,roiSize,sigma",
    [
        (np.ones((5, 4)), 1, 0),
        (np.zeros((4, 4)), 1, 0),
        (np.ones((4, 4)), 3, 0),
        (np.ones((4, 4)), 1, -1),
    ],
)
def test_invalid_bayer_shading_maps_raise(utils_module, flat, roiSize, sigma):
    with pytest.raises(ValueError):
        utils_module.build_bayer_shading_map(flat, roiSize=roiSize, sigma=sigma)


def test_lens_shading_rejects_mismatched_or_nonpositive_response(utils_module):
    with pytest.raises(ValueError, match="matching shapes"):
        utils_module.correct_bayer_lens_shading(np.ones((4, 4)), np.ones((4, 6)))
    response = np.ones((4, 4))
    response[0, 0] = 0
    with pytest.raises(ValueError, match="positive"):
        utils_module.correct_bayer_lens_shading(np.ones((4, 4)), response)


@pytest.mark.parametrize(
    "mosaic,dark,black,white,threshold",
    [
        (np.zeros((4, 4)), np.zeros((4, 5)), 0, 100, 5),
        (np.zeros((3, 4)), np.zeros((3, 4)), 0, 100, 5),
        (np.full((4, 4), np.nan), np.zeros((4, 4)), 0, 100, 5),
        (np.zeros((4, 4)), np.zeros((4, 4)), [1, 2], 100, 5),
        (np.zeros((4, 4)), np.zeros((4, 4)), 100, 100, 5),
        (np.zeros((4, 4)), np.zeros((4, 4)), 0, 100, 0),
        (np.zeros((4, 4)), np.zeros((4, 4)), 0, np.inf, 5),
    ],
)
def test_invalid_inputs_raise(utils_module, mosaic, dark, black, white, threshold):
    with pytest.raises(ValueError):
        utils_module.correct_raw_sensor(
            mosaic, dark, black, white, defectThresholdDN=threshold,
        )


@pytest.fixture
def pipeline_factory(utils_module, monkeypatch):
    from types import SimpleNamespace

    class RawCapture:
        raw_pattern = np.array([[0, 1], [3, 2]])
        raw_colors_visible = np.tile(raw_pattern, (4, 4))
        color_desc = b"RGBG"
        black_level_per_channel = [100] * 4
        white_level = 1000
        camera_whitebalance = [1] * 4
        sizes = SimpleNamespace(top_margin=0, left_margin=0)

        def __init__(self, path):
            self.raw_image_visible = np.full((8, 8), 100 if path == "dark" else 500)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(utils_module.rawpy, "imread", RawCapture)
    monkeypatch.setattr(utils_module, "_read_camera_id", lambda path: "test camera")
    monkeypatch.setattr(utils_module, "lens_id", lambda path: {
        "lensModel": "test lens", "focalLengthMm": 5,
        "iso": 100, "exposureTimeSeconds": 0.01,
    })
    return lambda: utils_module.classicImagePipeline("scene")


def test_all_pipeline_stages_are_timed_without_changing_results(
        utils_module, pipeline_factory, monkeypatch):
    import inspect
    from itertools import count

    pipeline = pipeline_factory()
    baseline = pipeline_factory()
    ticks = count()
    monkeypatch.setattr(utils_module, "perf_counter", lambda: next(ticks))
    stages = [
        ("subtract_black_level", {}),
        ("normalize_saturation", {}),
        ("correct_defective_pixels", {"darkPath": "dark", "defectThresholdDN": 10}),
        ("correct_lens_shading", {"flatPath": "flat", "roiSize": 2, "sigma": 0}),
        ("white_balance", {}),
        ("demosaic", {"method": "bilinear"}),
        ("denoise", {}),
        ("color_correct", {"matrix": np.eye(3), "referenceIlluminant": [0.3127, 0.3290]}),
        ("tone_curve", {}),
        ("sharpen", {}),
    ]
    for stage, parameters in stages:
        method = getattr(type(pipeline), stage)
        assert method.__name__ == stage
        assert inspect.signature(method) == inspect.signature(method.__wrapped__)
        assert getattr(pipeline, stage)(**parameters) is pipeline
        assert method.__wrapped__(baseline, **parameters) is baseline
        np.testing.assert_array_equal(pipeline.image, baseline.image)
        assert pipeline.history == baseline.history
        assert pipeline.domain == baseline.domain

    records = pipeline.timer.records
    assert [record["stage"] for record in records] == [stage for stage, _ in stages]
    # Flat subtraction runs on a separate pipeline: included in outer latency,
    # but never added as another top-level stage on the scene's timer.
    assert [record["seconds"] for record in records] == [1, 1, 1, 3, 1, 1, 1, 1, 1, 1]
    assert all(record["success"] for record in records)
    assert pipeline.timer.total_seconds == 12
    assert baseline.timer.records == []
    assert all(row["std_seconds"] is None for row in pipeline.timer.summary())


def test_timer_repeated_calls_summary_and_snapshots(utils_module, pipeline_factory, monkeypatch):
    pipeline = pipeline_factory().subtract_black_level().normalize_saturation().demosaic()
    pipeline.timer.clear()
    ticks = iter([10.0, 10.25, 11.0, 11.75])
    monkeypatch.setattr(utils_module, "perf_counter", lambda: next(ticks))
    original = pipeline.image.copy()
    identity = lambda image: image
    assert pipeline.denoise(method=identity).denoise(method=identity) is pipeline
    np.testing.assert_array_equal(pipeline.image, original)
    assert pipeline.timer.summary() == [{
        "stage": "denoise", "calls": 2, "total_seconds": 1.0,
        "mean_seconds": 0.5, "std_seconds": pytest.approx(np.sqrt(0.125)),
    }]
    assert pipeline.timer.total_seconds == 1.0
    records = pipeline.timer.records
    records[0]["seconds"] = 999
    assert pipeline.timer.records[0]["seconds"] == 0.25
    saved = pipeline.timer.records
    summary = pipeline.timer.summary()
    timer = pipeline.timer
    assert pipeline.reset() is pipeline
    assert pipeline.timer is timer
    assert pipeline.timer.records == []
    assert pipeline.timer.summary() == []
    assert pipeline.timer.total_seconds == 0
    assert pipeline.history == []
    assert pipeline.domain == "raw_dn"
    np.testing.assert_array_equal(pipeline.image, pipeline.rawMosaic)
    assert len(saved) == 2
    assert summary[0]["total_seconds"] == 1.0


def test_failed_stage_records_time_and_preserves_exception(utils_module, pipeline_factory, monkeypatch):
    pipeline = pipeline_factory().subtract_black_level().normalize_saturation().demosaic()
    pipeline.timer.clear()
    original = pipeline.image.copy()
    history = list(pipeline.history)
    error = RuntimeError("denoiser failed")

    def fail(image):
        raise error

    ticks = iter([1.0, 1.5])
    monkeypatch.setattr(utils_module, "perf_counter", lambda: next(ticks))
    with pytest.raises(RuntimeError) as caught:
        pipeline.denoise(method=fail)
    assert caught.value is error
    assert pipeline.timer.records == [{"stage": "denoise", "seconds": 0.5, "success": False}]
    assert pipeline.timer.summary() == []
    assert pipeline.timer.total_seconds == 0
    np.testing.assert_array_equal(pipeline.image, original)
    assert pipeline.history == history


def test_timer_instances_and_invalid_stage_calls(utils_module, pipeline_factory, monkeypatch):
    first = pipeline_factory()
    second = pipeline_factory()
    assert first.timer is not second.timer
    ticks = iter([0.0, 0.125, 1.0, 1.25])
    monkeypatch.setattr(utils_module, "perf_counter", lambda: next(ticks))
    first.subtract_black_level()
    with pytest.raises(ValueError, match="Stage requires"):
        first.subtract_black_level()
    assert first.timer.total_seconds == 0.125
    assert [record["success"] for record in first.timer.records] == [True, False]
    assert first.timer.summary()[0]["calls"] == 1
    assert second.timer.records == []
    second.reset()
    assert len(first.timer.records) == 2


@pytest.fixture
def psnr_stages():
    return [
        ("subtract_black_level", {}),
        ("normalize_saturation", {}),
        ("correct_lens_shading", {"flatPath": "flat", "roiSize": 2, "sigma": 0}),
        ("white_balance", {"gains": [1.4, 1.0, 1.2]}),
        ("demosaic", {"method": "mhc"}),
        ("denoise", {"sigmaColor": 0.05, "sigmaSpace": 2}),
        ("color_correct", {"matrix": np.eye(3).tolist(),
                           "referenceIlluminant": [0.3127, 0.3290]}),
        ("tone_curve", {}),
        ("sharpen", {}),
    ]


def test_psnr_known_values_crop_and_no_implicit_clipping(utils_module):
    measure = utils_module.classicImagePipeline.measure_psnr
    reference = np.zeros((6, 6, 3))
    assert measure(reference + 0.1, reference)["psnr_db"] == pytest.approx(20)
    assert measure(reference + 0.1, reference)["mse"] == pytest.approx(0.01)
    assert measure(reference + 2, reference, peak=2)["psnr_db"] == pytest.approx(0)
    assert measure(reference - 2, reference)["mse"] == 4
    assert np.isinf(measure(reference, reference)["psnr_db"])
    image = reference.copy()
    image[0] = 1
    assert np.isfinite(measure(image, reference)["psnr_db"])
    assert np.isinf(measure(image, reference, border=1)["psnr_db"])


@pytest.mark.parametrize("shape,peak,border,value", [
    ((6, 6), 1, 0, 0), ((5, 6, 3), 1, 0, 0),
    ((6, 6, 3), 0, 0, 0), ((6, 6, 3), np.inf, 0, 0),
    ((6, 6, 3), 1, -1, 0), ((6, 6, 3), 1, 3, 0),
    ((6, 6, 3), 1, True, 0), ((6, 6, 3), 1, 0, np.nan),
])
def test_psnr_rejects_invalid_inputs(utils_module, shape, peak, border, value):
    with pytest.raises(ValueError):
        utils_module.classicImagePipeline.measure_psnr(
            np.full(shape, value), np.zeros((6, 6, 3)), peak=peak, border=border,
        )


def test_default_comparisons_match_manual_chains_and_preserve_state(
        pipeline_factory, psnr_stages):
    from copy import deepcopy

    pipeline = pipeline_factory()
    # Nonconstant, channel-dependent structure exercises MHC and nonlinear stages.
    rows, columns = np.indices((8, 8))
    mosaic = 130 + 30 * rows + 20 * columns + 60 * ((rows + columns) % 3)
    mosaic.flags.writeable = False
    pipeline.rawMosaic = mosaic
    pipeline.reset().subtract_black_level()
    image, history = pipeline.image.copy(), deepcopy(pipeline.history)
    timer, records, domain = pipeline.timer, pipeline.timer.records, pipeline.domain
    originalStages = deepcopy(psnr_stages)
    reference = np.full((8, 8, 3), 0.35)
    table = pipeline.compare_stage_orders(
        reference, psnr_stages, referenceLabel="Synthetic unit-test target", border=1,
    )
    assert len(table) == 5
    assert table["uncertainty_db"].isna().all()
    np.testing.assert_array_equal(pipeline.image, image)
    assert pipeline.history == history and pipeline.domain == domain
    assert pipeline.timer is timer and pipeline.timer.records == records
    assert psnr_stages == originalStages
    names = [name for name, _ in psnr_stages]
    expectedOrders = [names.copy() for _ in range(5)]
    expectedOrders[1].remove("white_balance")
    expectedOrders[1].insert(expectedOrders[1].index("demosaic") + 1, "white_balance")
    expectedOrders[2].remove("denoise")
    expectedOrders[2].insert(expectedOrders[2].index("color_correct") + 1, "denoise")
    expectedOrders[3].remove("sharpen")
    expectedOrders[3].insert(expectedOrders[3].index("tone_curve"), "sharpen")
    expectedOrders[4].remove("subtract_black_level")
    parametersByName = dict(psnr_stages)
    for index, order in enumerate(expectedOrders):
        manual = pipeline_factory()
        manual.rawMosaic = mosaic
        manual.reset()
        for name in order:
            parameters = deepcopy(parametersByName[name])
            if index == 1 and name == "white_balance":
                parameters["afterDemosaic"] = True
            if index == 4 and name == "normalize_saturation":
                parameters["allowBlackOffset"] = True
            getattr(manual, name)(**parameters)
        row = table.iloc[index]
        assert row["stage_order"] == " -> ".join(order)
        mse = np.mean((manual.image[1:-1, 1:-1] - reference[1:-1, 1:-1]) ** 2)
        assert row["mse"] == pytest.approx(mse)
        assert row["psnr_db"] == pytest.approx(-10 * np.log10(mse))
        assert row["cost_db"] == pytest.approx(table.iloc[0]["psnr_db"] - row["psnr_db"])
    assert table.iloc[0]["cost_db"] == 0
    assert table.iloc[1]["mse"] != pytest.approx(table.iloc[0]["mse"])


def test_explicit_ablation_flags_and_unequal_green_rejection(pipeline_factory):
    pipeline = pipeline_factory()
    with pytest.raises(ValueError, match="Stage requires"):
        pipeline.normalize_saturation()
    pipeline.normalize_saturation(allowBlackOffset=True)
    np.testing.assert_allclose(pipeline.image, 500 / 900)
    pipeline.demosaic()
    with pytest.raises(ValueError, match="Stage requires"):
        pipeline.white_balance()
    with pytest.raises(ValueError, match="equal green"):
        pipeline.white_balance([[2, 1], [1.1, 3]], afterDemosaic=True)
    pipeline.white_balance([2, 1, 3], afterDemosaic=True)
    assert pipeline.domain == "linear_camera_rgb"


def test_bilinear_white_balance_commutes(pipeline_factory):
    before = pipeline_factory().subtract_black_level().normalize_saturation()
    after = pipeline_factory().subtract_black_level().normalize_saturation()
    before.white_balance([1.5, 1, 2]).demosaic("bilinear")
    after.demosaic("bilinear").white_balance([1.5, 1, 2], afterDemosaic=True)
    np.testing.assert_allclose(before.image, after.image)


def test_comparison_custom_variants_errors_and_infinite_cost(pipeline_factory, psnr_stages):
    pipeline = pipeline_factory()
    reference = pipeline._fresh_run()._run_stages(psnr_stages).image
    table = pipeline.compare_stage_orders(
        reference, psnr_stages, referenceLabel="Self-reference software check only",
        variants={"Unchanged": psnr_stages},
    )
    assert np.isinf(table["psnr_db"]).all()
    assert table["cost_db"].isna().all()
    records = pipeline.timer.records
    for specification, kwargs, message in [
        (psnr_stages, {"referenceDomain": "linear_srgb"}, "ends in"),
        (psnr_stages, {"variants": {"Invalid": [("tone_curve", {})]}}, "Stage requires"),
        ([("reset", {})], {"variants": {}}, "processing methods"),
        (psnr_stages * 2, {"variants": {}}, "duplicate"),
        (psnr_stages, {"variants": {"Baseline": psnr_stages}}, "reserved"),
    ]:
        with pytest.raises(ValueError, match=message):
            pipeline.compare_stage_orders(reference, specification, referenceLabel="Test", **kwargs)
    assert pipeline.history == [] and pipeline.timer.records == records
    with pytest.raises(ValueError, match="full-resolution"):
        pipeline.compare_stage_orders(reference[:4], psnr_stages, referenceLabel="Test")
    with pytest.raises(ValueError, match="referenceLabel"):
        pipeline.compare_stage_orders(reference, psnr_stages, referenceLabel="")


def test_burst_averages_raw_before_rendering_and_preserves_input(
        utils_module, pipeline_factory, psnr_stages, monkeypatch):
    pipeline = pipeline_factory().subtract_black_level()
    originalImage = pipeline.image.copy()
    records = pipeline.timer.records
    originalReader = utils_module.rawpy.imread

    def varying_capture(path):
        capture = originalReader(path)
        if Path(path).name.startswith("reference"):
            capture.raw_image_visible[:] = 200 if Path(path).name == "reference1" else 400
        return capture

    monkeypatch.setattr(utils_module.rawpy, "imread", varying_capture)
    with pytest.warns(UserWarning, match="exploratory"):
        reference = pipeline.build_burst_reference(["reference1", "reference2"], psnr_stages)
    manual = pipeline_factory()
    manual.rawMosaic = np.full((8, 8), 300.0)
    manual.reset()._run_stages(psnr_stages)
    np.testing.assert_allclose(reference["image"], manual.image)
    assert reference["frameCount"] == 2
    assert reference["domain"] == "display_rgb"
    assert reference["referencePaths"] == [str(Path(path).resolve()) for path in ("reference1", "reference2")]
    assert reference["uncertainty_db"] is None
    np.testing.assert_array_equal(pipeline.image, originalImage)
    assert pipeline.timer.records == records
    for paths, message in [([], "nonempty"), (["scene"], "Exclude"),
                           (["reference1", "reference1"], "unique")]:
        with pytest.raises(ValueError, match=message):
            pipeline.build_burst_reference(paths, psnr_stages)


@pytest.mark.parametrize("mismatch", ["iso", "siteBlackLevels", "visibleColors", "siteWhiteBalanceGains"])
def test_burst_rejects_incompatible_metadata(pipeline_factory, psnr_stages, monkeypatch, mismatch):
    pipeline = pipeline_factory()
    constructor = type(pipeline).__init__

    def changed_metadata(self, path):
        constructor(self, path)
        if Path(path).name.startswith("reference"):
            if mismatch == "visibleColors":
                self.intrinsics[mismatch] = self.intrinsics[mismatch][::-1]
            else:
                self.intrinsics[mismatch] = self.intrinsics[mismatch] + 1

    monkeypatch.setattr(type(pipeline), "__init__", changed_metadata)
    stages = [(name, {} if name == "white_balance" else parameters)
              for name, parameters in psnr_stages]
    with pytest.warns(UserWarning, match="exploratory"):
        with pytest.raises(ValueError):
            pipeline.build_burst_reference(["reference1"], stages)


def test_cost_sign_allows_improvement(pipeline_factory, psnr_stages):
    pipeline = pipeline_factory()
    # Deliberately choose an artificial target close to the skip-black result;
    # this checks sign convention, not whether skipping black is a good camera ISP.
    variants = pipeline._default_psnr_variants(psnr_stages)
    reference = pipeline._fresh_run()._run_stages(variants["Skip black subtraction"]).image + 0.001
    table = pipeline.compare_stage_orders(
        reference, psnr_stages, referenceLabel="Artificial sign-convention target",
        variants={"Skip black subtraction": variants["Skip black subtraction"]},
    )
    assert table.iloc[1]["psnr_db"] > table.iloc[0]["psnr_db"]
    assert table.iloc[1]["cost_db"] < 0


def test_notebook_psnr_cell_validates_and_does_not_fabricate_results(utils_module, capsys):
    import nbformat

    notebookPath = Path(__file__).resolve().parents[1] / "02_main.ipynb"
    notebook = nbformat.read(notebookPath, as_version=4)
    nbformat.validate(notebook)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            compile(cell.source, f"02_main.ipynb:cell{index}", "exec")
    comparisonCell = next(cell for cell in notebook.cells
                          if cell.cell_type == "code" and "psnrInputPath =" in cell.source)
    # Avoid reload of the dynamically imported test module; exercise the actual cell.
    from types import SimpleNamespace
    namespace = {
        "importlib": SimpleNamespace(reload=lambda module: module), "utils": utils_module,
        "Path": Path, "whiteBalanceGains": [1, 1, 1], "measuredMatrix": np.eye(3),
        "referenceIlluminant": [0.3127, 0.3290],
    }
    exec(comparisonCell.source, namespace)
    assert namespace["psnrComparison"] is None
    assert namespace["psnrReference"] is None
    assert "PSNR table not measured" in capsys.readouterr().out


def test_notebook_configured_comparison_call(utils_module, pipeline_factory):
    import nbformat
    from types import SimpleNamespace

    # The fixture installs an in-memory RAW reader; these are not camera measurements.
    pipeline_factory()
    notebook = nbformat.read(Path(__file__).resolve().parents[1] / "02_main.ipynb", as_version=4)
    source = next(cell.source for cell in notebook.cells
                  if cell.cell_type == "code" and "psnrInputPath =" in cell.source)
    source = source.replace("psnrInputPath = None", "psnrInputPath = Path('scene')")
    source = source.replace("psnrReferencePaths = []",
                            "psnrReferencePaths = [Path(f'reference{index}') for index in range(15)]")
    source = source.replace('"roiSize": 64', '"roiSize": 2')
    displayed = []
    namespace = {
        "importlib": SimpleNamespace(reload=lambda module: module), "utils": utils_module,
        "Path": Path, "whiteBalanceGains": [1.4, 1, 1.2], "measuredMatrix": np.eye(3),
        "referenceIlluminant": [0.3127, 0.3290], "display": displayed.append,
    }
    exec(source, namespace)
    assert len(displayed) == 1
    assert len(displayed[0]) == 5
    assert namespace["psnrReference"]["frameCount"] == 15
    assert namespace["psnrPipeline"].history == []
