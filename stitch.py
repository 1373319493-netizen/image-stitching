"""Two-image panorama: SIFT, RANSAC and multiband blending.

Run: python stitch.py
Put left.jpg and right.jpg beside this script. Outputs go to outputs/.
Set STITCH_NO_SHOW=1 to save figures without opening plot windows.
"""
from pathlib import Path
import os
import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)
figure_number = 0


def show_step():
    """Save the current figure and optionally display it."""
    global figure_number
    figure_number += 1
    plt.savefig(OUTPUT / f"step_{figure_number:02d}.png", dpi=160)
    if os.environ.get("STITCH_NO_SHOW") != "1":
        plt.show()
    plt.close()


# Step 1: Load inputs. Shared buildings provide the overlap.
# Observation: the sky has less texture than the building facades.
left = cv2.imread(str(ROOT / "left.jpg"))
right = cv2.imread(str(ROOT / "right.jpg"))
if left is None or right is None:
    raise FileNotFoundError("Place left.jpg and right.jpg beside stitch.py.")

left_rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
right_rgb = cv2.cvtColor(right, cv2.COLOR_BGR2RGB)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].imshow(left_rgb)
axes[0].set_title("Left image")

axes[1].imshow(right_rgb)
axes[1].set_title("Right image")

plt.tight_layout()
show_step()

# Step 2: Use grayscale intensity for feature detection.
left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].imshow(left_gray, cmap="gray")
axes[0].set_title("Left grayscale")

axes[1].imshow(right_gray, cmap="gray")
axes[1].set_title("Right grayscale")

plt.tight_layout()
show_step()

# Step 3: SIFT provides keypoints and 128-value descriptors.
# Observation: textured buildings supply more useful points than smooth sky.
sift = cv2.SIFT_create()

keypoints_left, descriptors_left = sift.detectAndCompute(left_gray, None)
keypoints_right, descriptors_right = sift.detectAndCompute(right_gray, None)

left_points = cv2.drawKeypoints(
    left_rgb, keypoints_left, None, color=(0, 255, 0)
)
right_points = cv2.drawKeypoints(
    right_rgb, keypoints_right, None, color=(0, 255, 0)
)

print("Left keypoints:", len(keypoints_left))
print("Right keypoints:", len(keypoints_right))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].imshow(left_points)
axes[0].set_title("Left SIFT keypoints")

axes[1].imshow(right_points)
axes[1].set_title("Right SIFT keypoints")

plt.tight_layout()
show_step()

# Step 4: Compare descriptors using L2 distance, not pixel coordinates.
matcher = cv2.BFMatcher(cv2.NORM_L2)

matches = matcher.knnMatch(
    descriptors_left,
    descriptors_right,
    k=2
)

print("Candidate match groups:", len(matches))

# Keep the best candidate only when it clearly beats the second best.
good_matches = []

for pair in matches:
    if len(pair) < 2:
        continue

    best, second = pair

    if best.distance < 0.75 * second.distance:
        good_matches.append(best)

print("Match groups before ratio test:", len(matches))
print("Matches after ratio test:", len(good_matches))

matches_image = cv2.drawMatches(
    left_rgb, keypoints_left,
    right_rgb, keypoints_right,
    good_matches[:30],
    None,
    matchColor=(0, 255, 0),
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

plt.figure(figsize=(12, 5))
plt.imshow(matches_image)
plt.title("First 30 matches after ratio test")
plt.axis("off")
plt.tight_layout()
show_step()

points_left = []
points_right = []

for match in good_matches:
    points_left.append(keypoints_left[match.queryIdx].pt)
    points_right.append(keypoints_right[match.trainIdx].pt)

points_left = np.array(points_left, dtype=np.float32)
points_right = np.array(points_right, dtype=np.float32)

# Step 5: Map RIGHT coordinates into the LEFT reference frame.
# RANSAC rejects geometrically inconsistent pairs; inliers are not ground truth.
if len(good_matches) < 4:
    raise ValueError("At least four matched pairs are required.")
H, inlier_mask = cv2.findHomography(
    points_right,
    points_left,
    cv2.RANSAC,
    3.0
)

if H is None or inlier_mask is None:
    raise RuntimeError("Homography estimation failed.")

print("Homography H (right to left):")
print(H)

print("RANSAC inliers:", int(inlier_mask.sum()))
print("Total filtered matches:", len(good_matches))

inlier_matches = []

for match, flag in zip(good_matches, inlier_mask.ravel()):
    if flag == 1:
        inlier_matches.append(match)

inlier_image = cv2.drawMatches(
    left_rgb, keypoints_left,
    right_rgb, keypoints_right,
    inlier_matches,
    None,
    matchColor=(0, 255, 0),
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

plt.figure(figsize=(14, 6))
plt.imshow(inlier_image)
plt.title("RANSAC inlier matches")
plt.axis("off")
plt.tight_layout()
show_step()

# Step 6: Transform corners to compute a canvas that retains both views.
height_right, width_right = right.shape[:2]

corners_right = np.array([
    [0, 0],
    [width_right, 0],
    [width_right, height_right],
    [0, height_right]
], dtype=np.float32).reshape(-1, 1, 2)

corners_right_transformed = cv2.perspectiveTransform(
    corners_right, H
)

print("Transformed right-image corners:")
print(corners_right_transformed.reshape(-1, 2))

height_left, width_left = left.shape[:2]

corners_left = np.array([
    [0, 0],
    [width_left, 0],
    [width_left, height_left],
    [0, height_left]
], dtype=np.float32)

all_corners = np.concatenate(
    (corners_left, corners_right_transformed.reshape(-1, 2)),
    axis=0
)

x_min, y_min = np.floor(all_corners.min(axis=0)).astype(int)
x_max, y_max = np.ceil(all_corners.max(axis=0)).astype(int)

canvas_width = x_max - x_min
canvas_height = y_max - y_min

# Shift both images equally so all output coordinates are nonnegative.
offset_x = -x_min
offset_y = -y_min

T = np.array([
    [1, 0, offset_x],
    [0, 1, offset_y],
    [0, 0, 1]
], dtype=np.float64)

print("Canvas translation T:")
print(T)

right_warped = cv2.warpPerspective(
    right_rgb,
    T @ H,
    (int(canvas_width), int(canvas_height))
)

plt.figure(figsize=(12, 6))
plt.imshow(right_warped)
plt.title("Right image warped onto panorama canvas")
plt.axis("off")
plt.tight_layout()
show_step()

# Step 7: Direct overwrite is a baseline, not the final fusion.
# Observation: an abrupt transition is especially visible in the sky.
panorama_preview = right_warped.copy()

panorama_preview[
    offset_y:offset_y + height_left,
    offset_x:offset_x + width_left
] = left_rgb

plt.figure(figsize=(12, 6))
plt.imshow(panorama_preview)
plt.title("Initial panorama - left image overwrites overlap")
plt.axis("off")
plt.tight_layout()
show_step()

# Step 8: Coverage masks distinguish empty canvas from real dark pixels.
mask_left = np.zeros(
    (canvas_height, canvas_width), dtype=np.uint8
)

mask_left[
    offset_y:offset_y + height_left,
    offset_x:offset_x + width_left
] = 1

mask_right_original = np.ones(
    (height_right, width_right), dtype=np.uint8
)

mask_right = cv2.warpPerspective(
    mask_right_original,
    T @ H,
    (int(canvas_width), int(canvas_height)),
    flags=cv2.INTER_NEAREST
)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(mask_left, cmap="gray", vmin=0, vmax=1)
axes[0].set_title("Left image coverage")

axes[1].imshow(mask_right, cmap="gray", vmin=0, vmax=1)
axes[1].set_title("Right image coverage")

plt.tight_layout()
show_step()

overlap = (mask_left == 1) & (mask_right == 1)

left_canvas = np.zeros_like(right_warped)

left_canvas[
    offset_y:offset_y + height_left,
    offset_x:offset_x + width_left
] = left_rgb

# Step 9: Distance weights favor pixels farther from each image boundary.
distance_left = cv2.distanceTransform(mask_left, cv2.DIST_L2, 3)
distance_right = cv2.distanceTransform(mask_right, cv2.DIST_L2, 3)

distance_sum = distance_left + distance_right

weight_left = distance_left / np.maximum(distance_sum, 1e-6)
weight_right = distance_right / np.maximum(distance_sum, 1e-6)

# Step 10: Extend valid colors before building image pyramids.
# Observation during development: zero-filled inputs left a rectangular sky seam.
# Extension reduces contamination from empty black canvas during smoothing.
# These extrapolated colors are computational padding, not new scene content.
def extend_colors(image, mask):
    """Fill uncovered pixels using approximate nearest valid-pixel colors."""
    valid = mask > 0
    empty = (mask == 0).astype(np.uint8)

    _, labels = cv2.distanceTransformWithLabels(
        empty,
        cv2.DIST_L2,
        5,
        labelType=cv2.DIST_LABEL_PIXEL
    )

    colors = np.zeros((labels.max() + 1, 3), dtype=np.float32)
    colors[labels[valid]] = image[valid]

    extended = colors[labels]
    return extended


# Four reductions produce five levels; no claim of optimal tuning is made.
levels = 4

left_extended = extend_colors(left_canvas, mask_left)
right_extended = extend_colors(right_warped, mask_right)

# Step 11: Float pyramids allow negative residuals without uint8 overflow.
gaussian_left = [left_extended]
gaussian_right = [right_extended]

for level in range(levels):
    gaussian_left.append(cv2.pyrDown(gaussian_left[-1]))
    gaussian_right.append(cv2.pyrDown(gaussian_right[-1]))

# Step 12: Each residual is G[level] - upsample(G[level + 1]).
laplacian_left = []
laplacian_right = []

for level in range(levels):
    height, width = gaussian_left[level].shape[:2]

    expanded_left = cv2.pyrUp(
        gaussian_left[level + 1],
        dstsize=(width, height)
    )
    expanded_right = cv2.pyrUp(
        gaussian_right[level + 1],
        dstsize=(width, height)
    )

    laplacian_left.append(gaussian_left[level] - expanded_left)
    laplacian_right.append(gaussian_right[level] - expanded_right)

# Keep the smallest Gaussian image as the reconstruction base.
laplacian_left.append(gaussian_left[-1])
laplacian_right.append(gaussian_right[-1])

# Step 13: Smooth weights at matching resolutions.
gaussian_weight_left = [weight_left]
gaussian_weight_right = [weight_right]

for level in range(levels):
    gaussian_weight_left.append(
        cv2.pyrDown(gaussian_weight_left[-1])
    )
    gaussian_weight_right.append(
        cv2.pyrDown(gaussian_weight_right[-1])
    )

# Step 14: Normalize weights per scale and blend RGB residuals.
blended_pyramid = []

for level in range(levels + 1):
    wl = gaussian_weight_left[level]
    wr = gaussian_weight_right[level]

    total = np.maximum(wl + wr, 1e-6)

    wl = (wl / total)[:, :, np.newaxis]
    wr = (wr / total)[:, :, np.newaxis]

    blended_layer = (
        laplacian_left[level] * wl
        + laplacian_right[level] * wr
    )

    blended_pyramid.append(blended_layer)

# Step 15: Reconstruct from the blended coarse base plus finer residuals.
panorama_float = blended_pyramid[-1].copy()

for level in range(levels - 1, -1, -1):
    height, width = blended_pyramid[level].shape[:2]

    panorama_float = cv2.pyrUp(
        panorama_float,
        dstsize=(width, height)
    )

    panorama_float = panorama_float + blended_pyramid[level]

panorama = np.clip(panorama_float, 0, 255).astype(np.uint8)

# Remove computational padding outside the original coverage union.
panorama[(mask_left == 0) & (mask_right == 0)] = 0

plt.figure(figsize=(12, 6))
plt.imshow(panorama)
plt.title("Multiband blended panorama")
plt.axis("off")
plt.tight_layout()
show_step()
# Save the full uncropped result; black areas have no input coverage.
saved = cv2.imwrite(
    str(OUTPUT / "panorama.png"),
    cv2.cvtColor(panorama, cv2.COLOR_RGB2BGR)
)
if not saved:
    raise RuntimeError("Could not save panorama.png.")

# Final assessment:
# The shared buildings establish a coherent wider view. Color extension and
# multiband blending improve the sky transition compared with zero padding.
# A single homography still stretches the right side; blending cannot correct
# parallax, restore lost resolution, or prove every correspondence correct.
# Black borders are retained to avoid silently cropping scene content.
