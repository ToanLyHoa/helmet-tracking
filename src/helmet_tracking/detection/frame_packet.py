import numpy as np
from dataclasses import dataclass


@dataclass
class FramePacket:
    stream_id: str
    frame_id: int
    image: np.ndarray
    timestamp: float
