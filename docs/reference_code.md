measurement1ImageFolder = Path("images")
measurement1ChartPaths = [
    measurement1ImageFolder / f"IMG_{imageNumber}.DNG"
    for imageNumber in ("0290", "0291", "0292")
]
measurement1FlatFieldPath = measurement1ImageFolder / "IMG_0293.DNG"
for imagePath in [*measurement1ChartPaths, measurement1FlatFieldPath]:
    if not imagePath.is_file():
        raise FileNotFoundError(f"Missing color-chart image: {imagePath.resolve()}")


# Black level subtraction on one RAW Bayer mosaic
importlib.reload(utils)

imagePath = measurement1ChartPaths[0]
with rawpy.imread(str(imagePath)) as raw:
    if raw.raw_pattern is None or raw.raw_pattern.shape != (2, 2):
        raise ValueError("Black level correction requires a 2 x 2 Bayer pattern")
    bayerMosaic = raw.raw_image_visible.astype(np.float64)
    visiblePattern = raw.raw_colors_visible[:2, :2].copy()
    visibleColors = np.array([chr(raw.color_desc[index]) for index in visiblePattern.flat]).reshape(2, 2)
    visibleMargins = (raw.sizes.top_margin, raw.sizes.left_margin)
    siteBlackLevels = np.asarray(raw.black_level_per_channel, dtype=np.float64)[visiblePattern]
    whiteLevel = raw.white_level

blackCorrectedMosaic = utils.subtract_black_level(bayerMosaic, siteBlackLevels)
saturationResult = utils.normalize_saturation(blackCorrectedMosaic, siteBlackLevels, whiteLevel)
normalizedMosaic = saturationResult["corrected"]

print(f"Image: {imagePath.name}; mosaic shape: {bayerMosaic.shape}")
print(f"Black levels by visible Bayer site (DN):\n{siteBlackLevels}")
print(f"Original range (DN): {bayerMosaic.min():.0f} to {bayerMosaic.max():.0f}")
print(f"Black-subtracted range (DN): {blackCorrectedMosaic.min():.0f} to "
      f"{blackCorrectedMosaic.max():.0f}")
print(f"White level (DN): {whiteLevel}; saturated samples: "
      f"{np.count_nonzero(saturationResult['saturationMask'])}")

      importlib.reload(utils)

project1FlatPath = Path("..") / "01_project" / "images" / "IMG_0297.DNG"
sceneLens = utils.lens_id(imagePath)
flatLens = utils.lens_id(project1FlatPath)
if (sceneLens["lensModel"] == "unknown" or
        any(sceneLens[key] != flatLens[key] for key in ("lensModel", "focalLengthMm", "imageSize"))):
    raise ValueError("Scene and Project 1 flat must use the same camera lens and image size")

with rawpy.imread(str(project1FlatPath)) as rawFlat:
    if rawFlat.raw_pattern is None or rawFlat.raw_pattern.shape != (2, 2):
        raise ValueError("Project 1 flat must have a 2 x 2 Bayer pattern")
    flatMosaic = rawFlat.raw_image_visible.copy()
    flatPattern = rawFlat.raw_colors_visible[:2, :2].copy()
    flatColors = np.array([chr(rawFlat.color_desc[index]) for index in flatPattern.flat]).reshape(2, 2)
    flatMargins = (rawFlat.sizes.top_margin, rawFlat.sizes.left_margin)
    flatBlackLevels = np.asarray(rawFlat.black_level_per_channel, dtype=np.float64)[flatPattern]
    flatWhiteLevel = rawFlat.white_level

if (flatMosaic.shape != bayerMosaic.shape or flatMargins != visibleMargins or
        not np.array_equal(flatColors, visibleColors)):
    raise ValueError("Scene and flat must have the same visible crop and Bayer phase")
if np.any(flatMosaic >= flatWhiteLevel):
    raise ValueError("Project 1 flat contains saturated samples")

flatBlackCorrected = utils.subtract_black_level(flatMosaic, flatBlackLevels)
shadingMap = utils.build_bayer_shading_map(flatBlackCorrected, roiSize=64, sigma=32)
shadingCorrectedMosaic = utils.correct_bayer_lens_shading(
    normalizedMosaic, shadingMap["normalizedFlat"],
)
print(f"Flat: {project1FlatPath.name}; Bayer sites:\n{visibleColors}")
print(f"Flat center means (black-subtracted DN):\n{shadingMap['centerMeans']}")
print(f"Normalized response range: {shadingMap['normalizedFlat'].min():.3f} to "
      f"{shadingMap['normalizedFlat'].max():.3f}")
print("Provisional: verify flat illumination and compare independent captures.")


figure, axis = plt.subplots(figsize=(10, 4))
for row, column in np.ndindex(2, 2):
    responsePlane = shadingMap["normalizedFlat"][row::2, column::2]
    centerRow = responsePlane.shape[0] // 2
    profile = responsePlane[centerRow - 8:centerRow + 8].mean(axis=0)
    axis.plot(np.linspace(0, 1, profile.size), profile,
              label=f"{visibleColors[row, column]} site ({row}, {column})")
axis.axhline(1, color="black", linestyle="--", linewidth=0.8)
axis.set(xlabel="Horizontal position across frame", ylabel="Center-normalized response",
         title="Project 1 flat: Bayer-site shading profiles")
axis.legend()
figure.tight_layout()
plt.show()

importlib.reload(utils)

checkLens = utils.lens_id(measurement1FlatFieldPath)
if any(sceneLens[key] != checkLens[key] for key in ("lensModel", "focalLengthMm", "imageSize")):
    raise ValueError("Validation flat must use the same camera lens and image size")
with rawpy.imread(str(measurement1FlatFieldPath)) as rawCheck:
    checkFlat = rawCheck.raw_image_visible.copy()
    checkPattern = rawCheck.raw_colors_visible[:2, :2].copy()
    checkColors = np.array([chr(rawCheck.color_desc[index]) for index in checkPattern.flat]).reshape(2, 2)
    checkMargins = (rawCheck.sizes.top_margin, rawCheck.sizes.left_margin)
    checkBlackLevels = np.asarray(rawCheck.black_level_per_channel, dtype=np.float64)[checkPattern]
    checkWhiteLevel = rawCheck.white_level
if (checkFlat.shape != bayerMosaic.shape or checkMargins != visibleMargins or
        not np.array_equal(checkColors, visibleColors)):
    raise ValueError("Validation flat must have the same visible crop and Bayer phase")
if np.any(checkFlat >= checkWhiteLevel):
    raise ValueError("Validation flat contains saturated samples")

checkBlackCorrected = utils.subtract_black_level(checkFlat, checkBlackLevels)
checkShadingCorrected = utils.correct_bayer_lens_shading(
    checkBlackCorrected, shadingMap["normalizedFlat"],
)
for row, column in np.ndindex(2, 2):
    print(f"{visibleColors[row, column]} site ({row}, {column}):")
    for label, image in (("before", checkBlackCorrected), ("after", checkShadingCorrected)):
        plane = image[row::2, column::2]
        height, width = plane.shape
        center = plane[height//2 - 32:height//2 + 32, width//2 - 32:width//2 + 32].mean()
        if center <= 0:
            raise ValueError("Validation flat center must be positive")
        corners = [plane[y:y + 64, x:x + 64].mean() / center for y, x in
                   ((0, 0), (0, width - 64), (height - 64, 0), (height - 64, width - 64))]
        print(f"  {label} corner/center ratios: {np.round(corners, 3)}")