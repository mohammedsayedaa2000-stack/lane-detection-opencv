"""Classical lane detection with OpenCV (Canny + ROI + Hough)."""

from .pipeline import LaneDetector, LaneParams

__all__ = ["LaneDetector", "LaneParams"]
