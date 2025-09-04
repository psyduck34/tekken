import cv2

# Load image
img = cv2.imread('frame_0000.png')

# Read bbox coordinates from bbox.txt
with open('bbox.txt', 'r') as f:
    x, y, w, h = map(int, f.readline().strip().split(','))

# Draw rectangle
cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

# Show image
cv2.imwrite('frame_0000_bbox.png', img)
print("Saved: frame_0000_bbox.png")