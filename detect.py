from ultralytics import YOLO

# Load pre-trained YOLOv8 model
model = YOLO("yolov8n.pt")

# Run detection on an image
results = model("https://ultralytics.com/images/bus.jpg", save=True)

print("Detection completed. Output image saved.")
