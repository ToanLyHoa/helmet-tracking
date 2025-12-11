import threading
import queue
import numpy as np

# Import YOLO (ultralytics)
from ultralytics import YOLO

from .frame_packet import FramePacket
from .detection import Detection


class DetectExecutor(threading.Thread):
    """
    Single predictor thread. Consumes FramePacket from `in_queue`, runs prediction
    using shared model (protected by lock), and posts results into the appropriate
    stream's result queue.
    """

    def __init__(
        self,
        model: YOLO,
        model_lock: threading.Lock,
        in_queue: queue.Queue,
        result_queues: dict[str, queue.Queue],
        conf: float = 0.25,
        img_size: int = 640,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.model = model
        self.model_lock = model_lock
        self.in_queue = in_queue
        self.result_queues = result_queues
        self.conf = conf
        self.imgsz = img_size
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def run(self):
        print("[Predictor] started")
        while not self._stop.is_set():
            try:
                packet: FramePacket = self.in_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                detections = self._predict_image(packet.image)
                # send results to the corresponding stream's result queue
                q = self.result_queues.get(packet.stream_id)
                if q:
                    q.put((packet.frame_id, detections, packet.timestamp))
            except Exception as e:
                print(
                    f"[Predictor] error predicting frame {packet.frame_id} from {packet.stream_id}: {e}"
                )
            finally:
                self.in_queue.task_done()
        print("[Predictor] stopped")

    def _predict_image(self, image: np.ndarray) -> list[Detection]:
        """
        Run model.predict on the image and translate to list[Detection].
        Protect model access with a lock because many threads may call predict.
        """
        with self.model_lock:
            # ultralytics Model can accept numpy array directly.
            # You may tune imgsz/conf etc.
            results = self.model.predict(
                source=image, imgsz=self.imgsz, conf=self.conf, verbose=False
            )
        # results is list-like; take first
        res = results[0]
        detections: list[Detection] = []

        # Resilient parsing for different ultralytics versions
        # preferred: res.boxes.xyxy, res.boxes.conf, res.boxes.cls, res.names
        names = res.names if hasattr(res, "names") else {}
        boxes = getattr(res, "boxes", None)
        if boxes is not None:
            # boxes may be a Boxes object with .xyxy, .conf, .cls (torch tensors)
            xyxy = getattr(boxes, "xyxy", None)
            confs = getattr(boxes, "conf", None)
            clss = getattr(boxes, "cls", None)
            if xyxy is not None and confs is not None and clss is not None:
                # convert to numpy
                xyxy = xyxy.cpu().numpy()
                confs = confs.cpu().numpy()
                clss = clss.cpu().numpy().astype(int)
                for b, c, cls in zip(xyxy, confs, clss):
                    x1, y1, x2, y2 = map(int, b.tolist())
                    label = names.get(int(cls), str(cls))
                    detections.append(
                        Detection(label=label, conf=float(c), bbox=(x1, y1, x2, y2))
                    )
                return detections

        # if nothing parsed, return empty
        return detections
