import cv2
import json
from pathlib import Path
import sys

"""
Usage:
    python src/click_quads_manual.py data/images_eval

- Left-click 4 times to mark the corners of the crosswalk (rough rectangle).
- Press 'r' to reset points for the current image.
- Press 'n' to save the quad and go to the next image.
- Press 'q' to quit early.

Quads are saved to annots/quads_manual/<image_name>.json
"""

if len(sys.argv) < 2:
    print("Usage: python src/click_quads_manual.py <image_folder>")
    sys.exit(1)

IMG_DIR = Path(sys.argv[1])
OUT_DIR = Path("annots/quads_manual")
OUT_DIR.mkdir(parents=True, exist_ok=True)

images = sorted([
    p for p in IMG_DIR.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
])

if not images:
    print("No images found in", IMG_DIR)
    sys.exit(0)

pts = []
current_img = None
clone = None
current_name = None

def on_mouse(event, x, y, flags, param):
    global pts, current_img
    if event == cv2.EVENT_LBUTTONDOWN:
        pts.append((float(x), float(y)))
        # draw point
        cv2.circle(current_img, (x, y), 5, (0, 0, 255), -1)
        # if we have 4 points, draw polygon
        if len(pts) == 4:
            for i in range(4):
                p1 = tuple(int(v) for v in pts[i])
                p2 = tuple(int(v) for v in pts[(i + 1) % 4])
                cv2.line(current_img, p1, p2, (0, 255, 0), 2)
        cv2.imshow("image", current_img)

for img_path in images:
    current_img = cv2.imread(str(img_path))
    if current_img is None:
        print("Could not read", img_path)
        continue

    clone = current_img.copy()
    current_name = img_path.name
    pts = []

    cv2.namedWindow("image", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("image", on_mouse)

    print(f"\nImage: {current_name}")
    print("Left-click 4 corners of the main crosswalk (roughly in order around it).")
    print("Keys: 'r' = reset, 'n' = save & next image, 'q' = quit.")

    while True:
        cv2.imshow("image", current_img)
        key = cv2.waitKey(20) & 0xFF

        if key == ord('r'):
            pts = []
            current_img = clone.copy()
            cv2.imshow("image", current_img)

        elif key == ord('n'):
            if len(pts) != 4:
                print("Need exactly 4 points before saving!")
                continue
            out_path = OUT_DIR / (current_name + ".json")
            json.dump(pts, open(out_path, "w"))
            print("Saved quad:", out_path)
            break

        elif key == ord('q'):
            print("Quitting.")
            cv2.destroyAllWindows()
            sys.exit(0)

cv2.destroyAllWindows()
print("Done annotating.")
