# EE513-project-02

## Problem

How should a RAW camera image be processed for human viewing, and does that
same processing help an object detector? This project implements an image
signal processor for iPhone 16 Bayer DNG captures, compares classical and
learned denoising, and measures image quality, CPU deployment cost, and changes
in detector outputs.

## Method

- **Classical ISP:** black-level subtraction, saturation normalization,
  per-Bayer-site lens shading, white balance, demosaicing, bilateral denoising,
  camera-to-XYZ-to-sRGB color correction, a display transfer curve, and
  sharpening. Bilinear and Malvar--He--Cutler (MHC) demosaicing are evaluated
  against a quarter-resolution reference built from averaged RAW bursts.
- **Learned denoising:** a 482,067-parameter residual U-Net trained with MSE
  on 100 synthetic pairs using the Project 1 ISO 40 Poisson--Gaussian noise
  calibration. Evaluation uses 576 real frame-crop pairs from three 16-frame
  bursts at ISO 160, 400, and 1600. Each input is compared with the mean of
  the other 15 frames; PSNR, SSIM, and LPIPS-AlexNet measure different aspects
  of the result.
- **Deployment:** export the trained denoiser to ONNX and run CPU inference
  with ONNX Runtime. Measure the learned stage at 256 x 256 separately from
  the full-resolution classical pipeline, discarding the first run.
- **Detection:** use pretrained COCO SSDLite320 MobileNetV3 Large at confidence
  threshold 0.5 on 17 paired scenes: phone HEIC, minimal RAW processing, and
  the full classical ISP. A separate experiment removes one ISP stage at a
  time and compares detection count and confidence on the same scenes.

## Results

The following values are from `results2.json`; `+/-` denotes sample standard
deviation, not a confidence interval.

### Real-burst denoising

| Method | PSNR (dB, higher better) | SSIM (higher better) | LPIPS (lower better) |
| --- | ---: | ---: | ---: |
| Noisy input | 43.230 +/- 4.331 |  | |
| Classical bilateral | 43.634 +/- 4.704 | 0.953 +/- 0.033 | 0.239 +/- 0.032 |
| Learned residual U-Net | 43.082 +/- 4.182 | 0.950 +/- 0.033 | 0.281 +/- 0.040 |

These spreads are across nine burst-by-noise-level group means, not 576
independent scenes. The bilateral filter has better aggregate scores here,
but these data do not establish a statistically significant difference.
Training ISO and test ISO differ, and each test ISO uses a different scene.
The noisy-input SSIM/LPIPS and per-ISO breakdown are available in the
[supplemental denoising results](results_denoising_by_iso.json) and report.

### CPU deployment

| Measurement | Mean +/- sample SD |
| --- | ---: |
| ONNX learned stage, 256 x 256 | 22.02 +/- 11.69 ms/frame |
| Classical ISP, 4032 x 3024 | 8780.60 +/- 700.48 ms/frame |
| Demosaicing fraction of full-pipeline wall time | 32.67% +/- 0.53 percentage points |

Measurements use an Intel Core Ultra 5 235U CPU. GPU timing was not measured.
The full-pipeline value uses three timed runs after warm-up and bilateral
denoising; it is not the runtime of the learned-denoiser demo.

### Detector outputs over 17 scenes

| Input | Total detections | Mean confidence +/- sample SD |
| --- | ---: | ---: |
| Phone ISP (HEIC) | 21 | 0.822 +/- 0.102 |
| Minimal RAW path | 17 | 0.717 +/- 0.139 |
| Full classical ISP | 12 | 0.707 +/- 0.135 |

Confidence statistics are across per-scene mean scores, excluding scenes with
no detections. More detections or higher confidence do **not** establish
greater accuracy: the phone output is a comparison reference, not ground
truth. The report includes an example of a confident false detection.
Whole-pipeline results cannot identify which individual stages help or hurt.
The [stage-removal results](results_detector_stage_ablation_average.json)
store the separate experiment's per-image measurements, averages, and
confidence SDs.

## One-command reproduction

To reproduce the **RAW-to-RGB inference demo without retraining**, run this
from this project's root directory in the EE513 course workspace:

```powershell
uv run --project ..\.. --group learning python -m nbconvert --to notebook --execute demo_video.ipynb --output demo_video.reproduced.ipynb --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=-1
```

Prerequisites:

- Install `uv` and use the course workspace's Python 3.12 environment and
  `pyproject.toml` (two directories above this project). The `learning` group
  supplies ONNX Runtime and the learning dependencies.
- The demo uses these repository-local inputs:
  - `RAW_PATH`: [images/detection/IMG_0443.DNG](images/detection/IMG_0443.DNG).
  - `FLAT_PATH`: [images/IMG_0297.DNG](images/IMG_0297.DNG), the Project 1
    calibration capture copied into this project.
  - `MODEL_PATH`: [compact_unet.onnx](compact_unet.onnx).
  The two demo captures are explicitly allowed by `.gitignore`; no sibling
  Project 1 image folder is needed. Update these notebook settings to try
  different inputs.

The command writes a separate executed notebook with the RAW preview, finished
RGB output, white-balance comparison, and noisy/bilateral/learned crop
comparison. It leaves the source notebook and saved result JSONs unchanged.
Full-resolution processing can take substantial CPU time and memory.

This command reproduces the inference demonstration, **not all report
measurements**. For those experiments, use `02_main.ipynb` for classical and
denoising evaluation, `deliverable_3.ipynb` for deployment and detection, and
`ambition_int8_quantization.ipynb` for quantization. Supply the original
evaluation captures (other DNG/HEIC files remain ignored by Git) and inspect
the notebooks' run/save flags before execution.
In particular, keep `USE_SAVED_DENOISER = True` to evaluate the exported model
without retraining.

## Initial RAW sensor correction

`helper/utils.py` provides independent black subtraction, saturation handling
and defect detection/correction stages. Pass visible 2D Bayer mosaics, a scalar
or visible 2-by-2 array of black levels, the measured white level, and an
explicitly chosen defect threshold in DN:

```python
blackCorrected = utils.subtract_black_level(sceneMosaic, siteBlackLevels)
saturation = utils.normalize_saturation(blackCorrected, siteBlackLevels, whiteLevel)
defects = utils.find_defective_pixels(darkMosaic, 8 * measuredReadNoiseDN)
correctedMosaic = utils.correct_defective_pixels(
    saturation["corrected"], defects["hotMask"] | defects["lowMask"],
)
```

The stages can be skipped or reordered for controlled experiments.
`correct_raw_sensor` remains available as a convenience wrapper for these same
stages in the order shown. The saturation mask describes original samples at or
above white, including defective samples.

Obtain the mosaics with `rawpy.imread(...).raw_image_visible.copy()` and the
site black levels using `raw.black_level_per_channel` indexed by
`raw.raw_colors_visible[:2, :2]`. Verify that the dark and scene captures use
the same sensor, lens, crop and visible CFA phase; select a dark frame at
appropriate ISO, exposure and temperature. The Project 1 ISO 40 read noise is
approximately 1.798 DN RMS; remeasure or validate it for other capture settings.

Defect detection compares each dark pixel with the local median of its own Bayer
site and returns hot and low *candidate* masks, plus a mask of original samples
at or above white. It replaces candidates with non-defective same-site
neighbors. It retains negative black-subtracted values and clips at white before
replacement. Check candidates against additional dark frames: one frame can
contain noise outliers, and a pixel stuck at the normal black level cannot be
identified from a dark frame alone. A flat field at a different signal level is
needed to detect that case.

An initial check of the Project 1 `dark2.DNG` capture (ISO 40, 1 s) with
`defectThresholdDN=8 * 1.798` found three high candidates at visible
row/column coordinates `(666, 1268)`, `(1074, 778)` and `(2662, 1898)`, and
no low candidates. These are not confirmed defects: the other available dark
frames have different exposure times. Repeat the check with multiple matched
dark frames before treating the candidates as a reusable defect map.

From the course repository root, run the focused tests with:

```text
uv run --no-sync pytest -q projects/02_project/tests/test_sensor_correction.py
```

## Bayer lens shading

The notebooks build a provisional map from the Project 1 flat capture now
stored locally at [images/IMG_0297.DNG](images/IMG_0297.DNG). The demo,
classical pipeline, and detector comparison use this local copy rather than
a sibling Project 1 directory.
Each of the four Bayer-site planes is smoothed and normalized to its own
central mean before correcting the scene:

```python
flatBlackCorrected = utils.subtract_black_level(flatMosaic, flatBlackLevels)
shadingMap = utils.build_bayer_shading_map(flatBlackCorrected, roiSize=64, sigma=32)
shadingCorrectedMosaic = utils.correct_bayer_lens_shading(
    normalizedMosaic, shadingMap["normalizedFlat"],
)
```

`roiSize` and `sigma` are in half-resolution Bayer-site pixels. The notebook
checks the flat's lens, crop, visible CFA phase and saturation; it plots each
site's response for inspection. Correction does not clip the scene, so values
above one are retained. The original sensor saturation mask remains relevant.

The Project 1 flat shows strong, asymmetric falloff. A single flat cannot
separate lens shading from uneven illumination; compare additional independent
uniformly illuminated captures and recapture if needed before relying on this
map or using it for color calibration. In an initial check using Project 2's
`IMG_0293.DNG` as a second flat, corrected corner-to-center ratios range from
about 0.71 to 1.79 across sites. The second flat may itself have uneven
illumination, so this is not ground truth, but it does not validate the map.
The current notebook skips defect correction until an appropriate matched dark
frame is available.

## Detector comparison

The Part C section of `deliverable_3.ipynb` compares the phone HEIC, the
minimal RAW path and the classical pipeline with bilateral denoising. Place
same-stem `.DNG` and `.HEIC` captures in `images/detection`. The flat defaults
to `images/IMG_0297.DNG`. The course `learning` environment also needs
`pillow-heif` for HEIC decoding. Run the detection cells to process all pairs;
set `RUN_DETECTION_COMPARISON` to false to skip the batch.

No manual alignment or cropping is required. The notebook saves per-scene and
per-class counts and confidence, individual detections, scene-level summaries,
and a configuration manifest in a timestamped `results/detection` directory.
Use `showImages=True` in `run_detection_batch` to display the three images
with detected boxes, labels and confidence scores; resizing affects only the plot.
Full-resolution RAW processing requires substantial memory.

The phone HEIC is a paired comparison reference, not ground truth. Class-count
differences and class-presence Jaccard describe general similarity; they do not
establish that individual objects match. The images may differ in framing,
resolution and phone processing. Summaries give scene-level means and sample
standard deviations. The minimal path is clipped to the detector's input range
without a tone or color transform, and its clipped-pixel fraction is recorded.
Interpret results alongside that clipping and the provisional shading map.
Whole-pipeline comparisons do not isolate individual stages. The assignment
requests JPEGs, so disclose HEIC use or confirm it is acceptable.

## ISO-noise retraining experiment

The optional ISO-noise experiment in `02_main.ipynb` fits a provisional
normalized-RAW variance model, `variance = a * signal + b`, from two pairs of
frames per burst. It uses the left 40% for fitting and tests on unsaturated
crops from the right half. The fitted profiles are sampled uniformly by ISO
when generating synthetic training patches. A fresh U-Net is compared with the
original ISO 40 U-Net, bilateral filter, and noisy input on identical
leave-one-out burst pairs. The checkpoint and detailed results are written to
`compact_unet_iso_noise.pt` and `results_iso_retraining.json`, without
replacing the baseline ONNX model.

Run the imports and Deliverable 2 setup and real-burst definition cells with
`USE_SAVED_DENOISER = True`, then set `RUN_ISO_EXPERIMENT = True`. Training and
full-frame RAW loading can take time and memory. The fits use the same scenes
as evaluation, though non-overlapping regions; they are not independent
flat-field calibrations. Motion and scene structure may bias the fits, the
model extrapolates outside their sampled intensity ranges, and a fitted zero
intercept does not establish zero read noise. One burst per ISO also confounds
ISO with scene. Use separate flat fields and held-out scenes for confirmation.

The completed CPU experiment used eight epochs of 1,200 synthetic patches.
Mean PSNR over 96 pairs per ISO was:

| ISO | Noisy | ISO 40 U-Net | ISO-noise U-Net | Bilateral |
| --- | ---: | ---: | ---: | ---: |
| 160 | 48.69 dB | 48.29 dB | 51.41 dB | 49.74 dB |
| 400 | 40.14 dB | 40.09 dB | 41.91 dB | 40.28 dB |
| 1600 | 42.87 dB | 42.77 dB | 45.41 dB | 43.15 dB |

These are a new spatially held-out crop selection, not the original
`results_denoising_by_iso.json` selection. Pairs share scenes and frames, so
their count is not a count of independent observations. The new checkpoint is
experimental; the original deployment model is unchanged.

After running the `CompactUNet` definition cell, load the experimental model
without changing the original deployment model:

```python
isoModel = CompactUNet()
isoModel.load_state_dict(torch.load(
    "compact_unet_iso_noise.pt", map_location="cpu", weights_only=True,
))
isoModel.eval()
```

## Full-pipeline timing

The full-resolution timing cells in `deliverable_3.ipynb` benchmark the
classical bilateral pipeline after one discarded warm-up. Run the imports and
Part C Detection setup cells and configure the RAW and flat paths. The benchmark
runs by default; set `RUN_FULL_TIMING` to false to skip it. The outer wall timer
includes RAW loading through sharpening;
`PipelineTimer` records the individual stages, including flat loading and
shading-map construction. Detector inference, display and file writing are
excluded. The notebook reports a mean and sample SD across repeated runs,
identifies the slowest mean stage and reports its fraction of wall time.
Optionally save these measurements to `results2.json` only after inspecting
them. This full-resolution CPU run can require substantial memory and time.

On November 30, 2026, `IMG_0431.DNG` (4032 x 3024 visible pixels) took
8780.60 +/- 700.48 ms per frame on an Intel Core Ultra 5 235U CPU, over three
timed runs after warm-up. Demosaicing was the slowest stage, at 32.67 +/- 0.53%
of wall time. This is the classical bilateral pipeline, not the ONNX denoiser.
The separate 256 x 256 learned-stage timing and `latency_image_size_px` in
`results2.json` describe only that denoiser microbenchmark.