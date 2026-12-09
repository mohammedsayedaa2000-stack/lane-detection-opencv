"""Download free sample dashcam videos into data/.

The clips come from Udacity's open-source "CarND-LaneLines-P1" repository
(MIT licence): https://github.com/udacity/CarND-LaneLines-P1
"""

import urllib.request
from pathlib import Path

BASE = "https://github.com/udacity/CarND-LaneLines-P1/raw/master/test_videos/"
VIDEOS = ["solidWhiteRight.mp4", "solidYellowLeft.mp4", "challenge.mp4"]


def main() -> None:
    data_dir = Path(__file__).parent / "data"
    data_dir.mkdir(exist_ok=True)
    for name in VIDEOS:
        target = data_dir / name
        if target.exists():
            print(f"already present: {target}")
            continue
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(BASE + name, target)
    print("done.")


if __name__ == "__main__":
    main()
