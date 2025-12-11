import cv2
import threading
import queue
from ultralytics import YOLO

from helmet_tracking.detection.detect_executor import DetectExecutor


def test_detect_executor_initialization():
    model = YOLO("data/yolo8l.pt")  # Example model
    model_lock = threading.Lock()
    in_queue = queue.Queue()
    result_queues = {"stream1": queue.Queue()}

    executor = DetectExecutor(
        model=model,
        model_lock=model_lock,
        in_queue=in_queue,
        result_queues=result_queues,
        conf=0.3,
        img_size=512,
    )

    executor._predict_image(cv2.imread("assets/hard_hat_workers1049.png"))

    assert executor.model == model
    assert executor.model_lock == model_lock
    assert executor.in_queue == in_queue
    assert executor.result_queues == result_queues
    assert executor.conf == 0.3
    assert executor.imgsz == 512
