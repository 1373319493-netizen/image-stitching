# Image Stitching

A step-by-step two-image panorama project using OpenCV, NumPy and Matplotlib.
The report uses a plain document layout and includes the complete code,
intermediate figures, observations and conclusions.

![Final panorama](outputs/panorama.png)

## Report and files

- [Complete PDF report](output/pdf/Panorama_Stitching_Report.pdf)
- [Stitching source](stitch.py)
- [Final panorama](outputs/panorama.png)
- [Measured results](outputs/metrics.json)
- [Sky seam comparison](outputs/sky_comparison.png)
- [Download project ZIP](Image_Stitching_Project.zip)

`left.jpg` and `right.jpg` are the original user-provided assignment images.
The `outputs/` directory contains the intermediate figures and final result.

## Run

Python 3.12 is recommended; the recorded run used Python 3.12.7.
From the project directory on Windows:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe stitch.py
```

Close each figure window to proceed to the next step. To save figures without
opening windows:

```powershell
$env:MPLBACKEND = "Agg"
$env:STITCH_NO_SHOW = "1"
.\.venv\Scripts\python.exe stitch.py
```

The two input images must remain beside `stitch.py`. Outputs are saved relative
to the script, so no machine-specific path changes are required.

## Method and observations

1. Read both images and use grayscale images for SIFT detection.
2. Match descriptors using L2 distance and a two-neighbor ratio test of 0.75.
3. Estimate a right-to-left homography with RANSAC and a 3-pixel threshold.
4. Transform the image corners to determine the full canvas and translation.
5. Build coverage masks and distance-based blending weights.
6. Extend valid pixel colors into uncovered areas for pyramid computation.
7. Blend five Gaussian/Laplacian levels and reconstruct the panorama.

The recorded run retained 330 matches and 305 RANSAC inliers (92.4%). Median
inlier reprojection error was approximately 0.288 pixels. These are fitting
statistics, not a ground-truth accuracy score. The output canvas is 838 x 545.

Color extension reduces the rectangular sky seam caused by zero-filled pyramid
inputs. Projective stretching, interpolation softness and black borders remain.
The implementation does not perform exposure compensation, optimal seam finding
or cylindrical projection.

## Rebuild report assets and PDF (optional)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-report.txt
.\.venv\Scripts\python.exe build_report_assets.py
.\.venv\Scripts\python.exe create_report.py
```

The submitted PDF is already included; report-generation packages are not needed
to run the stitching program. The ZIP includes the same useful project files,
but excludes Git history, the virtual environment, IDE settings, caches and
temporary rendering files.

