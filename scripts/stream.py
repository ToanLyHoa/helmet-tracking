"""
Prototype: multi-stream prediction with a single ultralytics YOLO model,
frame queue, one predictor thread, per-stream listener rules, console visualization.

Requirements:
  pip install ultralytics opencv-python
"""

import threading
import queue
import time
from dataclasses import dataclass
from typing import Any, Dict, Tuple, List, Callable, Optional
import cv2
import numpy as np

# Import YOLO (ultralytics)
from ultralytics import YOLO


@dataclass
class FramePacket:
    stream_id: str
    frame_id: int
    image: np.ndarray
    timestamp: float


@dataclass
class Detection:
    label: str
    conf: float
    bbox: Tuple[int, int, int, int]  # x1,y1,x2,y2


class ListenerRules:
    """
    Per-stream rules that examine detections and emit warnings.
    Configure class names for 'person' and 'helmet' to fit your model's labels.
    """

    def __init__(
        self,
        stream_id: str,
        danger_zone: Tuple[int, int, int, int],  # x1,y1,x2,y2
        person_label: str = "person",
        helmet_labels: List[str] = ("helmet", "hardhat"),
        min_conf: float = 0.25,
    ):
        self.stream_id = stream_id
        self.danger_zone = danger_zone
        self.person_label = person_label
        self.helmet_labels = set(helmet_labels)
        self.min_conf = min_conf

    def in_zone(self, bbox: Tuple[int, int, int, int]) -> bool:
        x1, y1, x2, y2 = bbox
        zx1, zy1, zx2, zy2 = self.danger_zone
        # simple IoU or center-in-rect check - use center-in-rect here
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        return zx1 <= cx <= zx2 and zy1 <= cy <= zy2

    def evaluate(self, detections: List[Detection]) -> Optional[str]:
        """
        Returns a warning string if any rule triggers, else None.
        Rules:
          - person in danger zone without helmet => "DANGER: person in danger zone WITHOUT HELMET"
          - person in danger zone (any) => "WARNING: person in danger zone"
          - person without helmet => "WARNING: person without helmet"
        Order: most severe first.
        """
        persons = [
            d
            for d in detections
            if d.label == self.person_label and d.conf >= self.min_conf
        ]
        helmets = [
            d
            for d in detections
            if d.label in self.helmet_labels and d.conf >= self.min_conf
        ]

        # For each person, see if there is a helmet overlapping (simple bbox overlap)
        for p in persons:
            p_in_zone = self.in_zone(p.bbox)
            has_helmet = False
            for h in helmets:
                if self._bboxes_overlap(p.bbox, h.bbox, min_iou=0.02):
                    has_helmet = True
                    break
            if p_in_zone and not has_helmet:
                return f"[{self.stream_id}] DANGER: person in danger zone WITHOUT HELMET (frame)"
        if any(self.in_zone(p.bbox) for p in persons):
            return f"[{self.stream_id}] WARNING: person in danger zone"
        # any person without helmet (anywhere)
        for p in persons:
            has_helmet = any(
                self._bboxes_overlap(p.bbox, h.bbox, min_iou=0.02) for h in helmets
            )
            if not has_helmet:
                return f"[{self.stream_id}] WARNING: person without helmet"
        return None

    @staticmethod
    def _bboxes_overlap(b1, b2, min_iou=0.01) -> bool:
        # compute IoU quickly
        x1, y1, x2, y2 = b1
        x3, y3, x4, y4 = b2
        xi1 = max(x1, x3)
        yi1 = max(y1, y3)
        xi2 = min(x2, x4)
        yi2 = min(y2, y4)
        inter_w = max(0, xi2 - xi1)
        inter_h = max(0, yi2 - yi1)
        inter_area = inter_w * inter_h
        if inter_area == 0:
            return False
        area1 = max(1, (x2 - x1) * (y2 - y1))
        area2 = max(1, (x4 - x3) * (y4 - y3))
        union = area1 + area2 - inter_area
        iou = inter_area / union
        return iou >= min_iou


class PredictorWorker(threading.Thread):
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
        result_queues: Dict[str, queue.Queue],
        conf: float = 0.25,
        imgsz: int = 640,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.model = model
        self.model_lock = model_lock
        self.in_queue = in_queue
        self.result_queues = result_queues
        self.conf = conf
        self.imgsz = imgsz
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

    def _predict_image(self, image: np.ndarray) -> List[Detection]:
        """
        Run model.predict on the image and translate to List[Detection].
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
        detections: List[Detection] = []

        # Resilient parsing for different ultralytics versions
        try:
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
        except Exception:
            pass

        # fallback: try parsing res.boxes.data or res.boxes.xyxy.tolist
        try:
            # alternative: res.boxes.xyxy.tolist()
            if hasattr(res, "boxes"):
                for box in res.boxes:
                    # box may be array-like: [x1,y1,x2,y2,conf,cls]
                    arr = np.array(box).tolist()
                    if len(arr) >= 6:
                        x1, y1, x2, y2, conf, cls = arr[:6]
                        label = getattr(res, "names", {}).get(int(cls), str(int(cls)))
                        detections.append(
                            Detection(
                                label=label,
                                conf=float(conf),
                                bbox=(int(x1), int(y1), int(x2), int(y2)),
                            )
                        )
                if detections:
                    return detections
        except Exception:
            pass

        # if nothing parsed, return empty
        return detections


class StreamWorker(threading.Thread):
    """
    Captures frames from a video source, pushes to shared queue for prediction,
    listens to its result queue for predictions, and runs per-stream listener rules.
    """

    def __init__(
        self,
        stream_id: str,
        source: Any,
        in_queue: queue.Queue,
        result_queue: queue.Queue,
        listener: ListenerRules,
        display: bool = False,
        capture_fps: Optional[float] = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.stream_id = stream_id
        self.source = source
        self.in_queue = in_queue
        self.result_queue = result_queue
        self.listener = listener
        self.display = display
        self.capture_fps = capture_fps
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def run(self):
        print(f"[Stream {self.stream_id}] started (source={self.source})")
        cap = cv2.VideoCapture(self.source)
        frame_id = 0
        last_read = time.time()
        while not self._stop.is_set():
            ret, frame = cap.read()
            if not ret:
                # stream finished or camera disconnected
                print(f"[Stream {self.stream_id}] capture ended")
                break
            ts = time.time()
            packet = FramePacket(
                stream_id=self.stream_id, frame_id=frame_id, image=frame, timestamp=ts
            )
            # push to global input queue (non-blocking try to avoid blocking capture)
            try:
                self.in_queue.put(packet, timeout=0.5)
            except queue.Full:
                print(
                    f"[Stream {self.stream_id}] input queue full - dropping frame {frame_id}"
                )

            # process any available result(s) for this stream (non-blocking)
            try:
                while True:
                    fid, detections, pred_ts = self.result_queue.get_nowait()
                    # evaluate rules
                    warning = self.listener.evaluate(detections)
                    # console visualization: print labels
                    self._console_visualize(fid, detections, warning)
                    # optional GUI visualize
                    if self.display:
                        vis_frame = self._draw_boxes(frame.copy(), detections)
                        # draw danger zone rect
                        zx1, zy1, zx2, zy2 = self.listener.danger_zone
                        cv2.rectangle(vis_frame, (zx1, zy1), (zx2, zy2), (0, 0, 255), 2)
                        cv2.imshow(f"Stream-{self.stream_id}", vis_frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            self.stop()
                    self.result_queue.task_done()
            except queue.Empty:
                pass

            frame_id += 1
            # optional pacing to avoid hogging CPU
            if self.capture_fps:
                elapsed = time.time() - last_read
                target = 1.0 / self.capture_fps
                if elapsed < target:
                    time.sleep(target - elapsed)
                last_read = time.time()

        cap.release()
        if self.display:
            cv2.destroyWindow(f"Stream-{self.stream_id}")
        print(f"[Stream {self.stream_id}] stopped")

    def _console_visualize(
        self, frame_id: int, detections: List[Detection], warning: Optional[str]
    ):
        labels = (
            ", ".join([f"{d.label}:{d.conf:.2f}" for d in detections])
            if detections
            else "no detections"
        )
        msg = f"[{self.stream_id}] Frame {frame_id} -> {labels}"
        print(msg)
        if warning:
            print(warning)

    @staticmethod
    def _draw_boxes(frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
        for d in detections:
            x1, y1, x2, y2 = d.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{d.label} {d.conf:.2f}",
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
        return frame


def main():
    # --- configuration ---
    # Sources: can be file paths, camera indices, or RTSP URLs
    sources = {
        # "stream1": 0,  # or "video1.mp4"
        "stream2": "assets/test_video_2.mp4",
        "stream3": "assets/test_video_3.mp4",
    }

    # Danger zones per stream (example coordinates). Adjust to your frame size.
    danger_zones = {
        # "stream1": (100, 50, 400, 300),
        "stream2": (120, 60, 420, 320),
        "stream3": (50, 100, 300, 400),
    }

    # Model path
    model_path = "data/models/yolov5_hardhat_exp.pt"

    # --- shared resources ---
    in_queue = queue.Queue(maxsize=64)
    result_queues: Dict[str, queue.Queue] = {
        sid: queue.Queue() for sid in sources.keys()
    }

    # load single model
    print("[Main] Loading model...")
    model = YOLO(model_path)
    model_lock = threading.Lock()

    # create predictor worker
    predictor = PredictorWorker(
        model=model,
        model_lock=model_lock,
        in_queue=in_queue,
        result_queues=result_queues,
        conf=0.25,
        imgsz=640,
    )
    predictor.daemon = True
    predictor.start()

    # create and start stream workers
    streams = []
    for sid, src in sources.items():
        listener = ListenerRules(
            stream_id=sid,
            danger_zone=danger_zones[sid],
            person_label="person",  # change if your model uses different name
            helmet_labels=[
                "helmet",
                "hardhat",
            ],  # change to match your model's helmet label(s)
            min_conf=0.25,
        )
        sw = StreamWorker(
            stream_id=sid,
            source=src,
            in_queue=in_queue,
            result_queue=result_queues[sid],
            listener=listener,
            display=False,
        )
        sw.daemon = True
        sw.start()
        streams.append(sw)

    print("[Main] All workers started. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("[Main] Stopping...")
    finally:
        for s in streams:
            s.stop()
        predictor.stop()
        # allow threads to finish
        time.sleep(1)
        print("[Main] Exited.")


if __name__ == "__main__":
    main()
