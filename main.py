"""
Command-line entry point: read a video, detect lanes on every frame, save the result.

Examples:
    python main.py                                   # uses data/solidWhiteRight.mp4
    python main.py --input data/solidYellowLeft.mp4
    python main.py --input my_video.mp4 --output output/my_result.mp4 --show
    python main.py --debug                           # 2x2 grid of pipeline steps
    python main.py --no-color                        # disable HLS colour filter (for comparison)
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

from lane_detection import LaneDetector, LaneParams


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lane detection on a road video.")
    parser.add_argument("--input", "-i", default="data/solidWhiteRight.mp4",
                        help="Path to the input video.")
    parser.add_argument("--output", "-o", default=None,
                        help="Path for the output video (default: output/<input>_lanes.mp4).")
    parser.add_argument("--show", action="store_true",
                        help="Show a live preview window while processing (press q to quit).")
    parser.add_argument("--debug", action="store_true",
                        help="Save a 2x2 grid of intermediate steps instead of the plain result.")
    parser.add_argument("--no-color", action="store_true",
                        help="Disable HLS white/yellow colour filtering (original grayscale pipeline).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Input video not found: {input_path}\n"
              "Run `python download_sample.py` to fetch sample videos.", file=sys.stderr)
        return 1

    suffix = ("_debug" if args.debug else "_lanes") + ("_nocolor" if args.no_color else "")
    output_path = Path(args.output) if args.output else Path("output") / f"{input_path.stem}{suffix}.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Open the input video and read its properties -----------------------
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        print(f"Could not open video: {input_path}", file=sys.stderr)
        return 1
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    # --- Create the output video writer (same size and fps as input) --------
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    detector = LaneDetector(LaneParams(use_color_filter=not args.no_color))
    frames = 0
    start = time.perf_counter()

    # --- Process frame by frame ---------------------------------------------
    while True:
        ok, frame = capture.read()
        if not ok:                     # end of video
            break
        result = detector.process(frame, debug=args.debug)
        writer.write(result)
        frames += 1

        if args.show:
            cv2.imshow("Lane detection (q to quit)", result)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if frames % 50 == 0:
            print(f"  processed {frames}/{total} frames", end="\r")

    elapsed = time.perf_counter() - start
    capture.release()
    writer.release()
    cv2.destroyAllWindows()

    print(" " * 40, end="\r")          # clear the progress line
    print(f"Done: {frames} frames in {elapsed:.1f}s "
          f"({frames / max(elapsed, 1e-9):.0f} FPS). Saved to {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
