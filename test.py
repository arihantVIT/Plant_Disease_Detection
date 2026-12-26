import cv2
import pandas as pd
from pathlib import Path

base = Path(__file__).resolve().parent
image_name = "DSC00028.JPG"

# 1. Annotations (your row; add more rows here, or load a file later)
cols = ["filename", "x1", "y1", "x2", "y2", "annotator", "extra"]
ann = pd.DataFrame(
    [["DSC00028.JPG", 3444, 1916, 3852, 2116, "Tyr", 26]],
    columns=cols,
)
rows = ann[ann["filename"] == image_name]

# 2. Load the image
image_path = base / "images_handheld" / image_name
image = cv2.imread(str(image_path))
if image is None:
    raise FileNotFoundError(f"Could not load image: {image_path}")

# 3. Draw each lesion
line_color = (0, 255, 0)   # green (BGR)
box_color = (0, 0, 255)    # red (BGR)
thickness = 3

for r in rows.itertuples():
    if r.x1 == r.y1 == r.x2 == r.y2 == 0:   # image has no lesions
        continue
    p1, p2 = (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2))

    cv2.line(image, p1, p2, line_color, thickness)      # lesion axis
    cv2.circle(image, p1, 6, line_color, -1)            # endpoints
    cv2.circle(image, p2, 6, line_color, -1)

    tl = (min(p1[0], p2[0]), min(p1[1], p2[1]))         # approximate box
    br = (max(p1[0], p2[0]), max(p1[1], p2[1]))
    cv2.rectangle(image, tl, br, box_color, 2)

print(f"{len(rows)} annotation row(s) for {image_name}")

# 4. Resize to fit 1200x800 and display
height, width = image.shape[:2]
scale = min(1200 / width, 800 / height, 1.0)
display_image = cv2.resize(
    image, (int(width * scale), int(height * scale)),
    interpolation=cv2.INTER_AREA,
)

cv2.imshow("Annotations", display_image)
cv2.waitKey(0)
cv2.destroyAllWindows()