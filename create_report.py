"""Build the English submission PDF from executed project artifacts."""
from pathlib import Path
import json
import textwrap
from xml.sax.saxutils import escape
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / 'outputs'
OUT = ROOT / 'output' / 'pdf'
OUT.mkdir(parents=True, exist_ok=True)
M = json.loads((ASSETS / 'metrics.json').read_text())
SOURCE = (ROOT / 'stitch.py').read_text(encoding='utf-8')
DEST = OUT / 'Panorama_Stitching_Report.pdf'
W, H = A4
C = canvas.Canvas(str(DEST), pagesize=A4)
C.setTitle('Two-Image Panorama Stitching - Process, Code and Evaluation')
C.setAuthor('Image Stitching Project')
margin = 46
width = W - 2 * margin
page = 0
y = 0
body = ParagraphStyle('body', fontName='Times-Roman', fontSize=11,
                      leading=15, textColor=HexColor('#000000'))
small = ParagraphStyle('small', parent=body, fontSize=9.5, leading=12,
                       textColor=HexColor('#000000'))

def start(title, subtitle='PROCESS AND OBSERVATIONS'):
    global page, y
    if page:
        C.showPage()
    page += 1
    C.setFillColor(HexColor('#000000'))
    C.setFont('Times-Bold', 14)
    C.drawString(margin, H-62, title)
    C.setFont('Times-Roman', 10)
    C.drawCentredString(W/2, 25, str(page))
    y = H - 86

def para(text, style=body, gap=10):
    global y
    p = Paragraph(text, style)
    _, h = p.wrap(width, 700)
    assert y-h > 49, ('Page overflow', page, text[:40], y, h)
    p.drawOn(C, margin, y-h)
    y -= h + gap

def heading(text):
    para('<b>' + text + '</b>', gap=5)

def picture(name, caption, maxh=220):
    global y
    path = ASSETS / name
    reader = ImageReader(str(path))
    iw, ih = reader.getSize()
    scale = min(width/iw, maxh/ih)
    dw, dh = iw*scale, ih*scale
    assert y-dh > 75, ('Image overflow', page, name)
    C.drawImage(reader, margin+(width-dw)/2, y-dh, dw, dh)
    y -= dh + 7
    para(caption, small, gap=12)

start('Two-Image Panorama Stitching', 'COMPUTER VISION PROJECT  /  ENGLISH SUBMISSION')
para('A step-by-step implementation using OpenCV, NumPy and Matplotlib. '
     'The objective is to combine two overlapping city photographs into a wider view '
     'and document the geometric and blending decisions.')
picture('panorama.png', 'Final output: full 838 x 545 canvas. Black areas are outside both input views; '
        'they are deliberately retained rather than cropped.', 310)
heading('Pipeline')
para('Read images → grayscale → SIFT features → descriptor matching → ratio test → '
     'RANSAC homography → common canvas → coverage masks → color extension → '
     'Gaussian/Laplacian pyramids → weighted fusion → reconstruction.'.replace('→', ' &gt; '))
heading('Measured result')
para(f'{M["ratio_matches"]} ratio-filtered pairs; {M["inliers"]} RANSAC inliers '
     f'({100*M["inlier_ratio"]:.1f}%). Median inlier reprojection error: '
     f'{M["inlier_error_median"]:.3f} pixels. These are fitting statistics, not ground-truth stitching accuracy.')
para('This PDF includes intermediate figures, design choices, the complete executable source, '
     'and a final evaluation. Measurements were recomputed from the submitted code.', small)

start('1. Inputs and grayscale')
para('Each input is 400 x 300 pixels with three color channels. Both photographs contain '
     'the construction tower, blue facade and pale striped building. Those shared structures '
     'provide geometric correspondences; the smooth sky offers fewer distinctive textures.')
picture('step_01.png', 'Figure 1. Original inputs. Convert OpenCV BGR arrays to RGB for correct display.', 215)
para('Grayscale is used only for feature detection. RGB copies are retained for warping and '
     'the final panorama. This separates intensity-based matching from color rendering.')
picture('step_02.png', 'Figure 2. Grayscale images preserve building edges and window structure.', 215)

start('2. Features and candidate matches')
para(f'SIFT detected {M["left_keypoints"]} left-image keypoints and {M["right_keypoints"]} '
     'right-image keypoints. Each descriptor contains 128 values summarizing local image structure. '
     'SIFT was selected to tolerate moderate scale and rotation differences.')
picture('step_03.png', 'Figure 3. SIFT detections concentrate on textured buildings; smooth sky is less informative.', 200)
para('A brute-force L2 matcher finds two right-image candidates per left-image descriptor. '
     'Keep the nearest candidate only when d1 &lt; 0.75 d2. The threshold rejects ambiguous '
     'descriptor matches but does not guarantee geometric correctness.')
picture('step_04.png', 'Figure 4. First 30 surviving matches, shown to limit clutter; these are not ranked top-30 matches.', 200)
para(f'{M["match_groups"]} candidate groups were reduced to {M["ratio_matches"]} matches. '
     'All retained pairs, not just the displayed subset, enter geometric estimation.', small)

start('3. Geometry and the common canvas')
para('Estimate H from right-image coordinates to left-image coordinates using RANSAC with a '
     '3-pixel reprojection threshold. The left image defines the reference plane. A single '
     'homography is a useful approximation here, but is not a general model for depth-dependent parallax.')
picture('step_05.png', f'Figure 5. {M["inliers"]} inlier pairs. A high inlier fraction indicates model consistency, '
        'not proof that all pixels align.', 205)
para(f'Mean inlier error: {M["inlier_error_mean"]:.3f} px; median: '
     f'{M["inlier_error_median"]:.3f} px. These errors use the same matches used to fit H, '
     'so they are not held-out evaluation results.')
para('Transform the four right-image corners, combine them with the left corners, and round '
     'the bounds outward. The resulting canvas is 838 x 545 pixels. Translation T shifts both '
     'views by (0, 110), preserving relative alignment. The right image uses T @ H; the left uses T.')
picture('step_06.png', 'Figure 6. Warped right image before inserting the left image. The slanted boundary and '
        'right-side magnification come from projective geometry, not blending.', 205)

start('4. Coverage and blending weights')
picture('step_07.png', 'Figure 7. Direct overwrite baseline: left pixels replace right pixels in the overlap.', 170)
para('Hard overwrite can reveal an abrupt brightness transition, especially in the sky. '
     'Coverage masks describe which image supplies each pixel; black scene pixels remain valid '
     'and must not be confused with empty canvas.')
picture('step_08.png', f'Figure 8. Separate coverage masks. Their intersection contains {M["overlap_pixels"]:,} pixels.', 120)
para('Distance transforms measure approximate distance to zero-valued coverage pixels. '
     'At each location, wL = dL / max(dL + dR, 1e-6) and wR is defined similarly. '
     'This favors image interiors. The 3 x 3 distance approximation is not a limited search radius.')
picture('weights.png', 'Figure 9. Base blending weights: white = higher contribution, black = zero contribution.', 100)

start('5. Correcting the sky seam')
para('Development observation: multiband blending of zero-filled canvases produced a visible '
     'rectangular transition in the sky. Pyramid smoothing mixes valid pixels with the black '
     'padding. Resetting the exterior to black at the end cannot undo that internal contamination.')
heading('Boundary treatment')
para('Before building image pyramids, fill uncovered positions with approximate nearest valid '
     'pixel colors. distanceTransformWithLabels assigns the nearest valid-pixel label; an RGB '
     'lookup table then supplies its color. Original valid pixels are preserved exactly. '
     'Coverage masks and base weights are unchanged.')
picture('extension.png', 'Figure 10. Extended colors are computational padding only. They are not inferred scene content.', 170)
picture('sky_comparison.png', 'Figure 11. Controlled sky crop comparison. Geometry, weights and pyramid levels are identical; '
        'only zero padding versus color extension changes.', 150)
para('Observation: the conspicuous rectangular sky boundary is substantially reduced in the '
     'color-extension result. This is a visual comparison, not a ground-truth seam-quality score. '
     'Residual exposure variation may still remain; no exposure compensation is applied.')

start('6. Multiband blending and reconstruction')
para('Four pyrDown operations create five Gaussian levels. Floating-point arithmetic is used '
     'because detail residuals can be negative. For levels 0-3: L[i] = G[i] - '
     'pyrUp(G[i+1]). The fifth level retains the smallest Gaussian image.')
picture('gaussian.png', 'Figure 12. Gaussian pyramid. Panels are scaled for display; labels show actual pixel dimensions.', 135)
picture('laplacian.png', 'Figure 13. Red-channel residuals displayed with zero at middle gray and a fixed +/-50 range. '
        'Display clipping does not modify the computed residuals.', 135)
para('Build five Gaussian levels for each weight map. Normalize their sum again at each scale, '
     'then compute B[i] = wL[i] Lleft[i] + wR[i] Lright[i]. A singleton channel dimension '
     'broadcasts the same weight to R, G and B. The smallest Gaussian images are blended too.')
para('Start reconstruction at B[4]. Upsample to the exact next-layer dimensions and add its '
     'residual, repeating through B[0]. Clip the final values to [0, 255], convert to uint8 '
     'and reset the exterior of the coverage union to zero. Explicit upsample sizes handle odd dimensions.')
para('Multiband blending separates coarse brightness transitions from fine detail. It cannot '
     'repair parallax or recover detail lost through magnification. Four reductions are a '
     'reasonable starting choice, not the result of an exhaustive parameter search.', small)

# Complete source, with original line numbers and clearly marked display-only wraps.
lines = SOURCE.splitlines()
numbered = []
for no, line in enumerate(lines, 1):
    chunks = textwrap.wrap(line, width=94, replace_whitespace=False,
                           drop_whitespace=False, break_long_words=True,
                           break_on_hyphens=False) or ['']
    numbered.append((f'{no:03d}', chunks[0]))
    numbered.extend(('   ', '    ' + chunk) for chunk in chunks[1:])
rows_per_page = 58
for offset in range(0, len(numbered), rows_per_page):
    start(f'Complete source / {offset // rows_per_page + 1}', 'EXECUTABLE CODE  /  STITCH.PY')
    para('Place left.jpg and right.jpg beside stitch.py. Run: python stitch.py. '
         'Close each plot window to continue; STITCH_NO_SHOW=1 saves figures without windows. '
         'Outputs are written to outputs/. Line numbers are not part of the code.', small, gap=13)
    C.setFont('Courier', 8)
    for num, line in numbered[offset:offset+rows_per_page]:
        C.setFillColor(HexColor('#000000'))
        C.drawString(margin, y, num)
        C.setFillColor(HexColor('#000000'))
        C.drawString(margin+25, y, line)
        y -= 10.0
    assert y > 45, ('Code overflow', page, y)

start('Final evaluation and conclusion', 'RESULTS  /  LIMITATIONS  /  REPRODUCIBILITY')
picture('panorama.png', 'Final panorama, uncropped. No generated imagery or scene completion is used.', 265)
para('<b>Outcome.</b> The two views form a coherent wider city panorama. Feature matching and '
     'RANSAC provide a consistent alignment, and color extension substantially reduces the '
     'obvious sky seam relative to the zero-padding baseline. The result was accepted visually '
     'during development; it is not claimed to be distortion-free.')
para('<b>Limitations.</b> Right-side projective stretching and interpolation softness remain. '
     'The original inputs are only 400 x 300 pixels. A single homography can leave local '
     'misalignment in a scene with varying depth. Black borders are retained; cropping would '
     'lose field of view. Exposure compensation, seam optimization and cylindrical projection '
     'were not implemented.')
para('<b>Validation.</b> The submitted pipeline was rerun successfully. Output values are finite; '
     'color extension preserves all valid input pixels exactly; the final canvas dimensions '
     'are 838 x 545. The padding comparison holds geometry, weights and levels fixed. '
     'There is no ground-truth panorama, so no PSNR, SSIM or absolute alignment accuracy is claimed.')
para(f'<b>Environment.</b> Python {M["python"]}; OpenCV {M["opencv"]}; NumPy {M["numpy"]}; '
     f'Matplotlib {M["matplotlib"]}. Dependencies: opencv-python, numpy, matplotlib. '
     'The complete stitching source is included above; external PDF-generation packages are '
     'not required to run it.', small)
C.save()
reader = PdfReader(DEST)
text = '\n'.join(p.extract_text() or '' for p in reader.pages)
assert len(reader.pages) == page
assert 'Final evaluation and conclusion' in text
assert 'distanceTransformWithLabels' in text
assert '305' in text and '330' in text
print(f'Created {DEST} ({page} pages)')


