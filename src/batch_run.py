import os, json, cv2, csv
from pathlib import Path

from rectify import warp_topdown
from segment import stripe_mask_L
from score import coverage, contrast_L, continuity, decide

# ------------------------------------------------------------------
# Paths (relative to project root)
# ------------------------------------------------------------------
IMG_DIR   = "data/images_eval"
QUAD_DIR  = "annots/quads_manual"
OVL_DIR   = "reports/overlays"
FIG_DIR   = "reports/figures"
RESULTS   = "results/metrics.csv"

# make sure output directories exist
for d in [OVL_DIR, FIG_DIR, os.path.dirname(RESULTS)]:
    if d:  # empty string check for safety
        os.makedirs(d, exist_ok=True)

# ------------------------------------------------------------------
# Processing loop
# ------------------------------------------------------------------
rows = [['image', 'coverage', 'contrast', 'continuity', 'repaint', 'adaptive']]

for fn in sorted(os.listdir(IMG_DIR)):
    if not fn.lower().endswith(('.jpg', '.png', '.jpeg')):
        continue

    quad_path = os.path.join(QUAD_DIR, fn + '.json')
    if not os.path.exists(quad_path):
        continue

    img_path = os.path.join(IMG_DIR, fn)
    img = cv2.imread(img_path)
    if img is None:
        print(f"[WARN] Could not read image {img_path}")
        continue

    rect, _ = warp_topdown(img, json.load(open(quad_path)))

    base_name = fn.rsplit(".", 1)[0]

    # try both thresholds: Otsu and adaptive
    for adaptive in [False, True]:
        mask = stripe_mask_L(rect, adaptive=adaptive)
        cov  = coverage(mask)
        cm   = contrast_L(rect, mask)
        cont = continuity(mask)
        rep  = decide(cov, cm, cont)

        rows.append([
            fn,
            f'{cov:.2f}',
            f'{cm:.3f}',
            f'{cont:.3f}',
            int(rep),
            int(adaptive)
        ])

        ov = rect.copy()
        ov[mask > 0] = (0, 255, 0)
        ov_name = f'{base_name}_{"adp" if adaptive else "otsu"}.png'
        cv2.imwrite(os.path.join(OVL_DIR, ov_name), ov)

    # save rectified patch once
    rect_name = f'{base_name}_rect.png'
    cv2.imwrite(os.path.join(FIG_DIR, rect_name), rect)

# ------------------------------------------------------------------
# Save metrics CSV
# ------------------------------------------------------------------
with open(RESULTS, 'w', newline='') as f:
    csv.writer(f).writerows(rows)

print(f'Saved: {RESULTS}')
print(f'Overlays in: {OVL_DIR}')
print(f'Rectified patches in: {FIG_DIR}')
