# Lane Detection with Classical Computer Vision (OpenCV)

Detects lane lines in dashcam video with a classical computer-vision pipeline:
**HLS colour filtering → Canny edge detection → region-of-interest mask → Hough transform → lane averaging → temporal smoothing**.
It runs at roughly **170–190 FPS on a laptop CPU** (960×540 video) and needs no training data or GPU.

| Result (white lanes) | Result (yellow + white lanes) |
|---|---|
| ![white](docs/result_white.jpg) | ![yellow](docs/result_yellow.jpg) |

**Pipeline steps, side by side** (`python main.py -i data/challenge.mp4 --debug`):

![debug grid](docs/debug_grid.jpg)

---

## How it works

Every video frame goes through the steps below. Each step is its own function in
[`lane_detection/pipeline.py`](lane_detection/pipeline.py).

| # | Step | Function | Why |
|---|------|----------|-----|
| 0 | **HLS colour filter** | `color_mask` | Keeps only pixels that look like lane paint: *white* (lightness L ≥ 200) or *yellow* (hue 10–40 and saturation S ≥ 100). Everything else is set to black before edge detection, so concrete seams, shadows and the car's hood can't produce edges. See [why HLS](#why-hls-colour-filtering). |
| 1 | **Grayscale** | `to_grayscale` | Edges are changes in *brightness*; colour isn't needed and would triple the work. |
| 2 | **Gaussian blur** (5×5) | `gaussian_blur` | Suppresses asphalt texture and compression noise that would otherwise produce false edges. |
| 3 | **Canny edge detection** (50 / 150) | `detect_edges` | Computes the intensity gradient and keeps only thin, strong edges. Uses two thresholds (*hysteresis*): strong edges are kept, weak edges only if connected to a strong one. |
| 4 | **Region of interest** | `region_of_interest` | The camera is fixed to the car, so the ego-lane always appears in a trapezoid in front of it. Everything else (sky, trees, other cars) is masked out. Defined as fractions of the frame size, so it works at any resolution. |
| 5 | **Probabilistic Hough transform** | `detect_line_segments` | Each edge pixel "votes" for every line that could pass through it in (ρ, θ) parameter space. Lines with enough votes are returned as segments. |
| 6 | **Averaging & extrapolation** | `average_lane_lines` | Hough returns many short segments. They are split into left (negative slope) and right (positive slope), near-horizontal ones are rejected, and a **length-weighted average** of slope/intercept gives one line per side, extended from the bottom of the image to the horizon area. |
| 7 | **Temporal smoothing** | `LaneDetector._smooth` | An exponential moving average over frames removes jitter; if a lane is missing in a frame (e.g. a gap in dashed lines), the last estimate is kept. |
| 8 | **Overlay** | `draw_lanes` | Lanes and the drivable area are drawn on a separate layer and blended with the original frame. |

> **Note on image coordinates:** in OpenCV, *y* grows **downwards**. That's why the
> left lane (going up-and-right in the picture) has a *negative* slope.

All tunable values (colour ranges, Canny thresholds, ROI shape, Hough parameters, smoothing) live in the
`LaneParams` dataclass, so you can experiment without touching the algorithm.

### Why HLS colour filtering?

A grayscale image only stores **brightness**. On dark asphalt that's fine, because paint is much
brighter than the road. On light concrete, though, yellow paint and concrete have almost the
**same brightness**, so the edge between them is too weak for Canny to find. Meanwhile
concrete seams and tree shadows produce *strong* edges. The Hough step then picks the wrong line.

Colour gets rid of that problem, but only in the right colour space:

- In **BGR**, the same yellow line has very different B/G/R values in sun and in shadow, so a fixed range doesn't work.
- **HLS** separates *what colour* (Hue), *how bright* (Lightness) and *how vivid* (Saturation).
  White = "very light, any hue". Yellow = "hue ≈ 20, clearly saturated". Concrete is beige, with roughly the
  same hue as yellow but **low saturation** (≈ 30 versus ≈ 100+ for paint). The saturation threshold
  is what tells paint and concrete apart.

The thresholds were chosen by sampling pixel values in `challenge.mp4` and checking the resulting
masks visually. The filtered *grayscale* image (not just the binary mask) is passed on to Canny,
so edge strength still reflects real brightness differences.

---

## Project structure

```
lane-detection/
├── lane_detection/
│   ├── __init__.py
│   └── pipeline.py        # all processing steps + LaneDetector class
├── main.py                # CLI: read video → process → write video
├── download_sample.py     # fetches free sample dashcam videos into data/
├── requirements.txt
├── data/                  # input videos (git-ignored)
├── output/                # generated videos (git-ignored)
└── docs/                  # images used in this README
```

---

## Getting started

Requires Python 3.10+.

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download sample videos (Udacity CarND-LaneLines-P1, MIT licence)
python download_sample.py

# 4. Run
python main.py                                  # → output/solidWhiteRight_lanes.mp4
python main.py -i data/solidYellowLeft.mp4      # → output/solidYellowLeft_lanes.mp4
python main.py --debug                          # 2×2 grid of intermediate steps
python main.py -i data/challenge.mp4 --no-color # original grayscale pipeline, for comparison
python main.py -i your_video.mp4 --show         # live preview window (press q to quit)
```

| Option | Description |
|---|---|
| `-i, --input` | Input video (default `data/solidWhiteRight.mp4`) |
| `-o, --output` | Output path (default `output/<name>_lanes.mp4`) |
| `--show` | Display frames live while processing |
| `--debug` | Write a 2×2 visualisation of colour-filtered input / edges in ROI / Hough segments / result |
| `--no-color` | Disable the HLS colour filter (grayscale-only pipeline) |

**Using your own video:** a forward-facing dashcam mounted roughly in the centre works best.
If the camera position differs, adjust the `roi_*` fractions in `LaneParams`
(run with `--debug` to see the ROI drawn in blue).

**Other free video sources:**
the [Udacity CarND-Advanced-Lane-Lines](https://github.com/udacity/CarND-Advanced-Lane-Lines) repo
(`project_video.mp4`), the [comma.ai comma2k19](https://github.com/commaai/comma2k19) dataset,
[BDD100K](https://www.vis.xyz/bdd100k/), or royalty-free dashcam clips on [Pexels](https://www.pexels.com/search/videos/dashcam/).

---

## Results & limitations

| Video | Grayscale only (`--no-color`) | With HLS colour filter |
|---|---|---|
| `solidWhiteRight.mp4` | ✅ stable | ✅ stable |
| `solidYellowLeft.mp4` | ✅ stable | ✅ stable |
| `challenge.mp4` (concrete bridge, shadows) | ❌ left lane drifts onto the concrete | ✅ tracks both lanes |

**Measured on `challenge.mp4` (left/yellow lane, 251 frames):** distance between the detected line
and the nearest yellow-paint pixel, sampled along the lower part of the line:

| | Grayscale only | HLS filter |
|---|---|---|
| Frames with line within 5 px of the paint | 86 % | **100 %** |
| Mean offset | 1.8 px | **0.1 px** |
| Worst frame | 27.2 px | **3.9 px** |

> ⚠️ This is a *proxy* metric, not true ground truth: the reference "paint" pixels come from the
> same yellow threshold the filter uses, which favours the filtered version. It only checks the left
> lane. A real evaluation needs hand-labelled data (e.g. TuSimple / CULane).

![before vs after](docs/challenge_before_after.jpg)

**Remaining limitations**

- **Straight-line model:** Hough lines can't follow curves; the far end of the lane is off on bends.
- **Fixed ROI:** the trapezoid reaches the bottom of the frame, so on `challenge.mp4` the overlay is drawn onto the car's hood.
- **Fixed colour thresholds:** tuned on daylight footage; night, rain, worn or non-white/yellow markings (e.g. blue/orange construction lines) will need re-tuning.
- **Bright objects:** white cars and bright sky also pass the white filter; the ROI removes most of them, but a white car directly ahead in the lane could disturb the right line.

---

## Possible improvements

Roughly in order of effort:

1. ~~Colour thresholding in HLS space~~ ✅ done (see above).
2. **Adaptive thresholds** for both Canny and the colour filter (e.g. based on image statistics) for changing lighting.
3. **Outlier rejection:** discard a new detection if its slope changes too much from the previous frame (simple gating, like in a tracker).
4. **Perspective transform (bird's-eye view)** + **sliding-window search** + **2nd-order polynomial fit** to handle curves, plus estimates of **lane curvature** and the **vehicle's lateral offset**.
5. **Camera calibration** (`cv2.calibrateCamera`) to remove lens distortion before measuring anything.
6. **Kalman filter** on the lane parameters instead of a plain moving average.
7. **Deep learning:** segmentation or lane-specific networks (e.g. LaneNet, SCNN, UFLD, CLRNet) trained on CULane/TuSimple, which are robust to night, rain, worn markings and occlusion.
8. **Evaluation:** measure accuracy against labelled data (e.g. TuSimple) instead of judging visually.
9. **Deployment:** port to C++ / ROS 2 as a node publishing lane messages for a downstream planner.

---

## Tech stack

Python · OpenCV · NumPy

## Credits

Sample videos: [Udacity Self-Driving Car Nanodegree – CarND-LaneLines-P1](https://github.com/udacity/CarND-LaneLines-P1) (MIT licence).

## License

[MIT](LICENSE). Sample videos are © Udacity, MIT licence.
