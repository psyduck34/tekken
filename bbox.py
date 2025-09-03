import cv2
import numpy as np

# --- 1. SETUP ---
# Load the YOLOv8 model, exported to ONNX format
!wget https://github.com/ultralytics/ultralytics/releases/download/v8.1.0/yolov8n.onnx
model_path = 'yolov8n.onnx'
net = cv2.dnn.readNet(model_path)

# Load your image
image_path = 'path/to/your/image.png'
original_image = cv2.imread(image_path)

# Get the height and width of the image
H, W, _ = original_image.shape

# The classes the model was trained on (COCO dataset has 80 classes)
# You'll need a file with class names, one per line, or define them here.
# For example: class_list = ['person', 'bicycle', 'car', ...]
# Download from: https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/datasets/coco8.yaml
# (and then extract the names)
# Let's assume you have a file 'coco_classes.txt'
with open('coco_classes.txt', 'r') as f:
    class_list = [line.strip() for line in f.readlines()]


# --- 2. PREPARE THE IMAGE ---
# The model expects a square image (e.g., 640x640)
length = 640
# Create a blob from the image
# It resizes, scales pixel values to 0-1, and prepares it for the model
blob = cv2.dnn.blobFromImage(original_image, scalefactor=1/255.0, size=(length, length), swapRB=True)


# --- 3. RUN INFERENCE ---
# Set the blob as input to the network
net.setInput(blob)
# Perform a forward pass to get the model's output
outputs = net.forward()


# --- 4. PROCESS THE OUTPUT ---
# The output needs to be reshaped and transposed
# From (84, 8400) to (8400, 84) where 8400 is # of boxes, 84 is box info
outputs = np.array(outputs).squeeze().T

# Filter out detections with low confidence
boxes = []
scores = []
class_ids = []

for i in range(outputs.shape[0]):
    detection = outputs[i]
    # The first 4 values are bbox coords (center_x, center_y, width, height)
    # The rest are class scores
    classes_scores = detection[4:]
    class_id = np.argmax(classes_scores)
    score = float(classes_scores[class_id])

    if score > 0.5: # Confidence threshold
        scores.append(score)
        class_ids.append(class_id)
        # Convert model's output coords to image coords
        cx, cy, w, h = detection[:4]
        x1 = int((cx - w/2) * W)
        y1 = int((cy - h/2) * H)
        w = int(w * W)
        h = int(h * H)
        boxes.append([x1, y1, w, h])

# Apply Non-Maximum Suppression to remove overlapping boxes
indices = cv2.dnn.NMSBoxes(boxes, np.array(scores), 0.5, 0.5)


# --- 5. EXTRACT AND DISPLAY COORDINATES ---
for i in indices:
    box = boxes[i]
    x, y, w, h = box
    class_id = class_ids[i]
    score = scores[i]
    class_name = class_list[class_id]
    
    # The coordinates you want:
    x_min, y_min = x, y
    x_max, y_max = x + w, y + h
    
    print(f"Detected: {class_name} with {score:.2f} confidence")
    print(f"Coordinates [x_min, y_min, x_max, y_max]: [{x_min}, {y_min}, {x_max}, {y_max}]\n")
    
    # Draw the bounding box on the image
    cv2.rectangle(original_image, (x_min, y_min), (x_max, y_max), color=(0, 255, 0), thickness=2)
    cv2.putText(original_image, f"{class_name} {score:.2f}", (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

# Display the final image
cv2.imshow("Detections", original_image)
cv2.waitKey(0)
cv2.destroyAllWindows()