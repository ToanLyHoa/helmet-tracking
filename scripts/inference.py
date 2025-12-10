from ultralytics import YOLO

# Load a COCO-pretrained YOLOv5n model
model = YOLO("data/models/yolov5_hardhat_exp.pt")

model.info()

results = model.predict(source="assets/test_image.jpg", save=True)

a = 0
