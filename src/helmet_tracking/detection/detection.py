from dataclasses import dataclass


@dataclass
class Detection:
    label: str
    conf: float
    bbox: tuple[int, int, int, int]  # x1,y1,x2,y2
