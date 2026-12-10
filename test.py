import cv2

# 1. Load the image
image = cv2.imread("/home/arihant/Desktop/AI_ML/paper_from_scratch/images_handheld/DSC00026.JPG")

# 2. Define rectangle coordinates, color, and thickness
top_left = (2872, 1416)       # (x, y) coordinates of the top-left corner
bottom_right = (3152, 2016)   # (x, y) coordinates of the bottom-right corner
color = (0, 255, 0)         # Green in BGR format (Blue, Green, Red)
thickness = 3               # Line thickness in pixels (use -1 for a solid fill)

# 3. Draw the rectangle on the image
cv2.rectangle(image, top_left, bottom_right, color, thickness)

# Fit within a 1200×800 display area, preserving aspect ratio
height, width = image.shape[:2]
scale = min(1200 / width, 800 / height, 1.0)

display_image = cv2.resize(
    image,
    (int(width * scale), int(height * scale)),
    interpolation=cv2.INTER_AREA,
)

cv2.imshow("Image with Rectangle", display_image)

# 5. Wait for a key press and close the window
cv2.waitKey(0)
cv2.destroyAllWindows()
