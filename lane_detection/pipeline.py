"""
Classical lane detection pipeline.

Each step is a small, separate function so it can be understood, tested and
visualised on its own. The overall flow for one frame is:

    frame (BGR)
      -> color_mask (HLS)        : keep only white and yellow pixels (lane paint)
      -> to_grayscale            : drop colour, keep brightness (masked to paint)
      -> gaussian_blur           : smooth out noise so we don't detect fake edges
      -> detect_edges (Canny)    : find pixels where brightness changes sharply
      -> region_of_interest      : keep only the road area in front of the car
      -> detect_line_segments    : Hough transform -> many short line segments
      -> average_lane_lines      : merge segments into ONE left and ONE right lane
      -> smoothing (LaneDetector): average with previous frames to reduce jitter
      -> draw_lanes              : paint the lanes on top of the original frame
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# A lane line is stored as its two end points: (x1, y1, x2, y2) in pixels.
Line = tuple[int, int, int, int]


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
@dataclass
class LaneParams:
    """All tunable values in one place. The defaults work well for a
    forward-facing dashcam on a highway (e.g. the sample videos)."""

    # Colour filtering in HLS space (OpenCV ranges: H 0-180, L 0-255, S 0-255).
    # Set use_color_filter=False to get the original grayscale-only pipeline.
    use_color_filter: bool = True
    # White paint: very bright, any hue, any saturation.
    white_lower: tuple[int, int, int] = (0, 200, 0)
    white_upper: tuple[int, int, int] = (180, 255, 255)
    # Yellow paint: hue around 20 (= ~40 degrees), clearly saturated.
    # The saturation floor is what separates yellow paint from beige concrete.
    yellow_lower: tuple[int, int, int] = (10, 0, 100)
    yellow_upper: tuple[int, int, int] = (40, 255, 255)

    # Gaussian blur: kernel size must be odd. Bigger = smoother, but blurrier edges.
    blur_kernel: int = 5

    # Canny thresholds on gradient strength. Gradients above `high` are strong
    # edges; those between `low` and `high` are kept only if they touch a
    # strong edge. A 1:2 or 1:3 ratio is the usual rule of thumb.
    canny_low: int = 50
    canny_high: int = 150

    # Region of interest: a trapezoid, given as FRACTIONS of width/height so it
    # works for any video resolution. (0, 0) is the top-left corner.
    roi_bottom_left: tuple[float, float] = (0.10, 1.00)
    roi_top_left: tuple[float, float] = (0.45, 0.60)
    roi_top_right: tuple[float, float] = (0.55, 0.60)
    roi_bottom_right: tuple[float, float] = (0.95, 1.00)

    # Hough transform settings (see detect_line_segments for meaning).
    hough_rho: float = 2               # distance resolution in pixels
    hough_theta: float = np.pi / 180   # angle resolution in radians (1 degree)
    hough_threshold: int = 20          # min votes for a line to count
    hough_min_line_len: int = 20       # min segment length in pixels
    hough_max_line_gap: int = 100      # max gap to join two segments into one

    # Segments flatter than this |slope| are ignored (they are usually shadows,
    # cracks, or the car in front - not lane lines).
    min_abs_slope: float = 0.4

    # How high up the image the drawn lane lines reach (fraction of height).
    lane_top_y: float = 0.62

    # Temporal smoothing: weight of the NEW frame (0..1). Lower = smoother
    # but slower to react.
    smoothing_alpha: float = 0.2


# --------------------------------------------------------------------------- #
# Step 0: colour filtering
# --------------------------------------------------------------------------- #
def color_mask(frame: np.ndarray, params: LaneParams) -> np.ndarray:
    """Return a binary mask (255/0) of pixels that look like white or yellow paint.

    Why HLS instead of BGR? In BGR, "yellow" depends on how bright the scene
    is: a sunny yellow and a shaded yellow have very different B, G, R values.
    HLS separates the colour into:
      H (hue)        - WHICH colour it is (yellow ~ 20 in OpenCV's 0-180 scale)
      L (lightness)  - how bright it is
      S (saturation) - how strong / pure the colour is (grey = 0)
    So "white" becomes simply "L is high", and "yellow" becomes "H near 20 and
    S high", both of which stay fairly stable under shadows and sunlight."""
    hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
    white = cv2.inRange(hls, params.white_lower, params.white_upper)
    yellow = cv2.inRange(hls, params.yellow_lower, params.yellow_upper)
    return cv2.bitwise_or(white, yellow)


# --------------------------------------------------------------------------- #
# Step 1 + 2: pre-processing
# --------------------------------------------------------------------------- #
def to_grayscale(frame: np.ndarray) -> np.ndarray:
    """Convert a BGR colour image to a single-channel grayscale image.

    Edge detection only cares about brightness changes, so 3 colour channels
    would just triple the work without adding much information."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def gaussian_blur(image: np.ndarray, kernel_size: int) -> np.ndarray:
    """Smooth the image by averaging each pixel with its neighbours.

    Small noise (asphalt texture, compression artefacts) would otherwise
    create lots of tiny false edges in the next step."""
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


# --------------------------------------------------------------------------- #
# Step 3: edge detection
# --------------------------------------------------------------------------- #
def detect_edges(image: np.ndarray, low: int, high: int) -> np.ndarray:
    """Canny edge detection.

    Returns a binary image: 255 where there is an edge (a sharp change in
    brightness, like white paint next to dark asphalt), 0 everywhere else."""
    return cv2.Canny(image, low, high)


# --------------------------------------------------------------------------- #
# Step 4: region of interest
# --------------------------------------------------------------------------- #
def roi_vertices(shape: tuple[int, ...], params: LaneParams) -> np.ndarray:
    """Convert the fractional ROI corners into pixel coordinates."""
    height, width = shape[:2]
    corners = [
        params.roi_bottom_left,
        params.roi_top_left,
        params.roi_top_right,
        params.roi_bottom_right,
    ]
    points = [(int(fx * width), int(fy * height)) for fx, fy in corners]
    # fillPoly expects an array of polygons, each an array of int32 points.
    return np.array([points], dtype=np.int32)


def region_of_interest(edges: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    """Black out everything outside the polygon given by `vertices`.

    The camera is fixed on the car, so the lane lines always appear in roughly
    the same trapezoid in front of us. Ignoring the sky, trees and other lanes
    removes most of the edges we don't care about."""
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, vertices, 255)       # white polygon on black background
    return cv2.bitwise_and(edges, mask)     # keep edges only where mask is white


# --------------------------------------------------------------------------- #
# Step 5: Hough transform
# --------------------------------------------------------------------------- #
def detect_line_segments(edges: np.ndarray, params: LaneParams) -> np.ndarray | None:
    """Find straight line segments in the edge image (probabilistic Hough).

    Idea: every edge pixel "votes" for all the lines that could pass through
    it. Lines that collect many votes (>= hough_threshold) are real lines in
    the image. Returns an array of shape (N, 1, 4) with (x1, y1, x2, y2), or
    None if nothing was found."""
    return cv2.HoughLinesP(
        edges,
        rho=params.hough_rho,
        theta=params.hough_theta,
        threshold=params.hough_threshold,
        minLineLength=params.hough_min_line_len,
        maxLineGap=params.hough_max_line_gap,
    )


# --------------------------------------------------------------------------- #
# Step 6: merge segments into one left and one right lane line
# --------------------------------------------------------------------------- #
def make_line(slope: float, intercept: float, y_bottom: int, y_top: int) -> Line:
    """Turn y = slope * x + intercept into two end points at y_bottom and y_top.

    We solve for x:  x = (y - intercept) / slope."""
    x_bottom = int((y_bottom - intercept) / slope)
    x_top = int((y_top - intercept) / slope)
    return (x_bottom, y_bottom, x_top, y_top)


def average_lane_lines(
    segments: np.ndarray | None, shape: tuple[int, ...], params: LaneParams
) -> tuple[Line | None, Line | None]:
    """Split Hough segments into left/right lanes and average each group.

    In image coordinates y grows DOWNWARDS, so:
      - the LEFT lane goes up-and-right  -> negative slope
      - the RIGHT lane goes up-and-left  -> positive slope

    For each side we take a length-weighted average of slope and intercept
    (long segments are more reliable than short ones), then extrapolate the
    line from the bottom of the image up to `lane_top_y`."""
    if segments is None:
        return None, None

    height, width = shape[:2]
    left_fits, left_weights = [], []
    right_fits, right_weights = [], []

    for x1, y1, x2, y2 in segments.reshape(-1, 4):
        if x1 == x2:                         # vertical: slope is infinite, skip
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < params.min_abs_slope:  # too flat to be a lane line
            continue
        intercept = y1 - slope * x1
        length = np.hypot(x2 - x1, y2 - y1)

        # Use both the slope sign AND the position in the image, so a noisy
        # segment on the wrong half of the road doesn't get mixed in.
        if slope < 0 and max(x1, x2) < width * 0.55:
            left_fits.append((slope, intercept))
            left_weights.append(length)
        elif slope > 0 and min(x1, x2) > width * 0.45:
            right_fits.append((slope, intercept))
            right_weights.append(length)

    y_bottom = height
    y_top = int(height * params.lane_top_y)

    def fit_side(fits, weights) -> Line | None:
        if not fits:
            return None
        slope, intercept = np.average(fits, axis=0, weights=weights)
        return make_line(slope, intercept, y_bottom, y_top)

    return fit_side(left_fits, left_weights), fit_side(right_fits, right_weights)


# --------------------------------------------------------------------------- #
# Step 7: drawing
# --------------------------------------------------------------------------- #
def draw_lanes(
    frame: np.ndarray,
    left: Line | None,
    right: Line | None,
    line_color: tuple[int, int, int] = (0, 0, 255),   # BGR: red
    fill_color: tuple[int, int, int] = (0, 255, 0),   # BGR: green
    thickness: int = 10,
) -> np.ndarray:
    """Draw the lane lines (and the lane area between them) on the frame.

    We draw on a separate black "overlay" image and then blend it with the
    original frame, which makes the drawing semi-transparent."""
    overlay = np.zeros_like(frame)

    # Fill the drivable area between the two lanes, if both were found.
    if left is not None and right is not None:
        polygon = np.array(
            [[left[0], left[1]], [left[2], left[3]],
             [right[2], right[3]], [right[0], right[1]]],
            dtype=np.int32,
        )
        cv2.fillPoly(overlay, [polygon], fill_color)

    for line in (left, right):
        if line is not None:
            x1, y1, x2, y2 = line
            cv2.line(overlay, (x1, y1), (x2, y2), line_color, thickness)

    # result = 1.0 * frame + 0.4 * overlay  (clipped to 0..255)
    return cv2.addWeighted(frame, 1.0, overlay, 0.4, 0)


# --------------------------------------------------------------------------- #
# Putting it together (with memory between frames)
# --------------------------------------------------------------------------- #
@dataclass
class LaneDetector:
    """Runs the pipeline frame by frame and smooths results over time.

    A single frame can be noisy (a missing dash in a dashed lane, a shadow),
    so we blend each new detection with the previous one using an
    exponential moving average. If a lane is not found in a frame, we keep
    the last known position instead of letting it disappear."""

    params: LaneParams = field(default_factory=LaneParams)
    _left: np.ndarray | None = field(default=None, init=False, repr=False)
    _right: np.ndarray | None = field(default=None, init=False, repr=False)

    def _smooth(self, previous: np.ndarray | None, new: Line | None) -> np.ndarray | None:
        if new is None:
            return previous                  # nothing new: keep last estimate
        new_arr = np.array(new, dtype=np.float64)
        if previous is None:
            return new_arr                   # first detection: take it as is
        a = self.params.smoothing_alpha
        return a * new_arr + (1 - a) * previous

    def process(self, frame: np.ndarray, debug: bool = False) -> np.ndarray:
        """Detect lanes in one BGR frame and return the annotated frame.

        With debug=True, returns a 2x2 grid showing intermediate steps,
        which is very useful for tuning parameters."""
        p = self.params

        gray = to_grayscale(frame)
        if p.use_color_filter:
            # Keep brightness only where there is lane-coloured paint; everything
            # else (concrete, shadows, the car's hood) becomes black and can no
            # longer produce edges.
            gray = cv2.bitwise_and(gray, gray, mask=color_mask(frame, p))
        blurred = gaussian_blur(gray, p.blur_kernel)
        edges = detect_edges(blurred, p.canny_low, p.canny_high)
        vertices = roi_vertices(frame.shape, p)
        masked = region_of_interest(edges, vertices)
        segments = detect_line_segments(masked, p)
        left, right = average_lane_lines(segments, frame.shape, p)

        self._left = self._smooth(self._left, left)
        self._right = self._smooth(self._right, right)
        to_line = lambda arr: None if arr is None else tuple(int(v) for v in arr)

        result = draw_lanes(frame, to_line(self._left), to_line(self._right))

        if debug:
            return self._debug_view(frame, gray, masked, segments, vertices, result)
        return result

    @staticmethod
    def _debug_view(frame, gray, masked, segments, vertices, result) -> np.ndarray:
        """Build a 2x2 grid: filtered input | edges in ROI / Hough segments | result."""
        gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        masked_bgr = cv2.cvtColor(masked, cv2.COLOR_GRAY2BGR)
        cv2.polylines(masked_bgr, vertices, isClosed=True, color=(255, 0, 0), thickness=2)

        hough_bgr = frame.copy()
        if segments is not None:
            for x1, y1, x2, y2 in segments.reshape(-1, 4):
                cv2.line(hough_bgr, (x1, y1), (x2, y2), (0, 255, 255), 2)

        def label(img, text):
            img = img.copy()
            cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (255, 255, 255), 3, cv2.LINE_AA)
            return img

        top = np.hstack([label(gray_bgr, "1. Colour-filtered input"),
                         label(masked_bgr, "2. Canny edges in ROI")])
        bottom = np.hstack([label(hough_bgr, "3. Hough segments"),
                            label(result, "4. Final lanes")])
        grid = np.vstack([top, bottom])
        # Shrink back to the original frame size so the output video stays small.
        return cv2.resize(grid, (frame.shape[1], frame.shape[0]))
