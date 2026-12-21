"""클래스별로 잘라 둔 클립에서 3D 키포인트를 뽑는다.

data/raw_videos/<class>/<clip>.mp4  ->  data/raw_keypoints/<class>/<clip>.npz

이미 만들어진 .npz는 건너뛴다. 다시 뽑으려면 해당 파일을 지우고 실행.
"""
import os
import sys
from glob import glob

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p1_create_raw_keypoints import (  # noqa: E402
    RAW_VIDEO_DIR, RAW_KEYPOINT_DIR, extract_3d_keypoints,
)


def main():
    class_dirs = sorted(
        d for d in glob(os.path.join(RAW_VIDEO_DIR, "*"))
        if os.path.isdir(d) and not os.path.basename(d).startswith("_")
    )
    for class_dir in class_dirs:
        label = os.path.basename(class_dir)
        out_dir = os.path.join(RAW_KEYPOINT_DIR, label)
        os.makedirs(out_dir, exist_ok=True)

        for video in sorted(glob(os.path.join(class_dir, "*.mp4"))):
            name = os.path.splitext(os.path.basename(video))[0]
            if os.path.exists(os.path.join(out_dir, f"{name}.npz")):
                print(f"skip {label}/{name}")
                continue
            print(f"extract {label}/{name}")
            extract_3d_keypoints(video, out_dir, name)


if __name__ == "__main__":
    main()
