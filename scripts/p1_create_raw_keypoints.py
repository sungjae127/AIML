# scripts/download_and_extract.py

import os
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
TEST_VIDEO_DIR = os.path.join(ROOT, "data", "test_videos")      # self-filmed test clips: test_videos/<class>/*.mp4
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose


def new_pose_model():
    # One model per video: smooth_landmarks / tracking keep state between frames,
    # so a shared model would carry the last pose of one video into the next.
    return mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

def download_youtube(url):
    # 'WEB' client fails with current YouTube player code; 'ANDROID_VR' works (pytubefix 11.4)
    yt = YouTube(url, 'ANDROID_VR')
    name = yt.title.replace(" ", "_").replace("/", "_")
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0
    pose_model = new_pose_model()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()
    pose_model.close()

    if not pose_rows:
        print(f"[!] No pose detected, skipped: {video_path}")
        return None

    df = pd.DataFrame(pose_rows)
    n_detected = df["frame"].nunique()

    # extract local positions from pelvis


    os.makedirs(dir_path, exist_ok=True)
    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints → {out_path}  "
          f"(pose in {n_detected}/{frame_idx} frames)")
    return out_path


def extract_local_folder(video_root=RAW_VIDEO_DIR, keypoint_root=RAW_KEYPOINT_DIR,
                         skip_existing=True):
    """
    video_root/<class>/<clip>.mp4  ->  keypoint_root/<class>/<clip>.npz

    The clip file name is kept as is (e.g. 6Jn_OrIFAJg_1), because
    p2 reads the source-video id from it for the train/val split.
    Folders starting with '_' (e.g. _source: uncut originals) are skipped.
    """
    class_dirs = sorted(
        d for d in os.listdir(video_root)
        if os.path.isdir(os.path.join(video_root, d)) and not d.startswith("_")
    )
    if not class_dirs:
        print(f"[!] No class folders in {video_root}")
        return

    for cls in class_dirs:
        clips = sorted(f for f in os.listdir(os.path.join(video_root, cls))
                       if f.lower().endswith(".mp4"))
        print(f"\n[{cls}] {len(clips)} clips")
        for f in clips:
            name = os.path.splitext(f)[0]
            out_dir = os.path.join(keypoint_root, cls)
            if skip_existing and os.path.exists(os.path.join(out_dir, f"{name}.npz")):
                print(f"  skip (exists): {name}")
                continue
            extract_3d_keypoints(os.path.join(video_root, cls, f), out_dir, name)


def main():
    # "local"  : cut clips in data/raw_videos/<class>/ -> data/raw_keypoints/<class>/
    #            and (if present) data/test_videos/<class>/ -> data/test_keypoints/<class>/
    # "youtube": download url_list below and extract (original assignment flow)
    MODE = "local"

    if MODE == "local":
        extract_local_folder(RAW_VIDEO_DIR, RAW_KEYPOINT_DIR)
        if os.path.isdir(TEST_VIDEO_DIR):
            extract_local_folder(TEST_VIDEO_DIR, RAW_TEST_DIR)
        return

    # url_list=["https://youtube.com/shorts/fNvA0dU5fZM?si=FFBbj_IprAQ4S_fs",
    # "https://youtube.com/shorts/rCECyHdKGnA?si=CQ_qbTmh2p0k3oJ3",
    # "https://youtube.com/shorts/GX6Tl9KtQgE?si=hNApdx7ZNOY_U0su",
    # 'https://youtube.com/shorts/Xuzazm0VAik?si=2ugZmNk6XtKHCkxe',
    # "https://youtube.com/shorts/Z5IKezdRTKU?si=n7hRZHvkP2Z809hy",
    # "https://youtube.com/shorts/-XgnHvuScP8?si=yxnOz7JfpsjHnv7q"]
    # url_list = ["https://youtube.com/shorts/vl8sBA0oIYU?si=4qZn3gt-5u2hs2YY",
    #             "https://youtube.com/shorts/xXNFSn_GU7Y?si=xh9T-XFXJxbsSA5I",
    #             "https://youtube.com/shorts/cakv_6_PTBA?si=gqxtP8QKsfpJGsoY",
    #             "https://youtube.com/shorts/N62KmR7zN0A?si=vstkCnOmTsC60D1x",
    #             "https://youtube.com/shorts/3tvVRaFbKKE?si=afZR4ymGQJWGhvRQ"
    #             ]
    #url_list=["https://youtube.com/shorts/ogufY7Ak7dU?si=QnjmZOwAR0nAhRn-"]
    # url_list=["https://youtube.com/shorts/-5LhNSMBrEs?si=2QPPzJ2rRr5jDduz",
    #           "https://youtube.com/shorts/bT2iY8IjEU0?si=oeAC9nITvjEihN4N",
    #           "https://youtube.com/shorts/pILmKQe5V94?si=NxizuiMq1_wAk0oW"]
    # url_list=["https://youtube.com/shorts/636IhyuvN-4?si=mbA9cwv1UcDXlG-_",
    #           "https://youtube.com/shorts/4Ntle88WdKU?si=CaS2ZVKJzPsHAEHr",
    #           "https://youtube.com/shorts/p8eMhRdeX4g?si=Rn84gSdaR0aLualY",]
    url_list=["https://www.youtube.com/shorts/7Wc6DHlMfHQ"]
    for url in url_list:
        video_path, name = download_youtube(url)
        extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)
        # Optional : Diverse Types of Data

if __name__ == "__main__":
    main()
