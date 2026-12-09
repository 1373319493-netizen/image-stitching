"""Run the submitted pipeline and export figures and measured results."""
from pathlib import Path
import os
import runpy
import json
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
os.environ['STITCH_NO_SHOW'] = '1'
d = runpy.run_path(str(ROOT / 'stitch.py'))

def save(name, images, titles, gray=False):
    fig, axes = plt.subplots(1, len(images), figsize=(12, 4))
    for ax, im, title in zip(np.atleast_1d(axes), images, titles):
        ax.imshow(im, cmap='gray' if gray else None)
        ax.set_title(title, fontsize=11)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=180, bbox_inches='tight')
    plt.close(fig)

save('weights.png', [d['weight_left'], d['weight_right']],
     ['Left weight', 'Right weight'], True)
save('overlap.png', [d['overlap']], ['Common coverage'], True)
save('extension.png', [np.uint8(d['left_extended']), np.uint8(d['right_extended'])],
     ['Extended left colors (padding only)', 'Extended right colors (padding only)'])
save('gaussian.png', [im / 255 for im in d['gaussian_left']],
     [f'G{i}: {im.shape[1]} x {im.shape[0]}' for i, im in enumerate(d['gaussian_left'])])
save('laplacian.png', [np.clip(im[:, :, 0] / 100 + .5, 0, 1) for im in d['laplacian_left'][:-1]],
     [f'L{i}: red-channel residual' for i in range(4)], True)

# Controlled comparison: same geometry, weights and levels; only input padding differs.
def zero_padding_baseline():
    pyramids = []
    for im in (d['left_canvas'], d['right_warped']):
        g = [im.astype(np.float32)]
        for _ in range(d['levels']):
            g.append(cv2.pyrDown(g[-1]))
        lp = [g[i] - cv2.pyrUp(g[i+1], dstsize=(g[i].shape[1], g[i].shape[0]))
              for i in range(d['levels'])] + [g[-1]]
        pyramids.append(lp)
    blend = []
    for i in range(d['levels'] + 1):
        a, b = d['gaussian_weight_left'][i], d['gaussian_weight_right'][i]
        total = np.maximum(a + b, 1e-6)
        blend.append(pyramids[0][i] * (a/total)[:, :, None]
                     + pyramids[1][i] * (b/total)[:, :, None])
    result = blend[-1]
    for layer in reversed(blend[:-1]):
        result = cv2.pyrUp(result, dstsize=(layer.shape[1], layer.shape[0])) + layer
    result = np.uint8(np.clip(result, 0, 255))
    result[(d['mask_left'] == 0) & (d['mask_right'] == 0)] = 0
    return result

baseline = zero_padding_baseline()
cv2.imwrite(str(OUT / 'zero_padding_baseline.png'), cv2.cvtColor(baseline, cv2.COLOR_RGB2BGR))
save('comparison.png', [baseline, d['panorama']], ['Before: zero-filled pyramids', 'After: extended-color pyramids'])
y0 = int(d['offset_y']) + 10
y1 = int(d['offset_y']) + 105
x0 = int(d['offset_x']) + 160
x1 = int(d['offset_x']) + 430
save('sky_comparison.png', [baseline[y0:y1, x0:x1], d['panorama'][y0:y1, x0:x1]],
     ['Sky detail: zero padding', 'Sky detail: color extension'])

projected = cv2.perspectiveTransform(d['points_right'].reshape(-1, 1, 2), d['H']).reshape(-1, 2)
errors = np.linalg.norm(projected - d['points_left'], axis=1)
inliers = d['inlier_mask'].ravel().astype(bool)
metrics = {
    'python': sys.version.split()[0], 'opencv': cv2.__version__,
    'numpy': np.__version__, 'matplotlib': matplotlib.__version__,
    'left_shape': list(d['left'].shape), 'right_shape': list(d['right'].shape),
    'left_keypoints': len(d['keypoints_left']), 'right_keypoints': len(d['keypoints_right']),
    'match_groups': len(d['matches']), 'ratio_matches': len(d['good_matches']),
    'inliers': int(inliers.sum()), 'inlier_ratio': float(inliers.mean()),
    'inlier_error_median': float(np.median(errors[inliers])),
    'inlier_error_mean': float(np.mean(errors[inliers])),
    'canvas': [int(d['canvas_width']), int(d['canvas_height'])],
    'overlap_pixels': int(d['overlap'].sum()), 'H': d['H'].tolist(),
    'levels': d['levels'] + 1,
}
(OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
assert np.isfinite(d['panorama_float']).all()
assert np.array_equal(d['left_extended'][d['mask_left'] > 0], d['left_canvas'][d['mask_left'] > 0])
assert np.array_equal(d['right_extended'][d['mask_right'] > 0], d['right_warped'][d['mask_right'] > 0])
print(json.dumps(metrics, indent=2))
