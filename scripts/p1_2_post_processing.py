# scripts/p1_2_post_processing.py
# raw keypoints(.npz) 후처리: 발이 땅(y=0) 위에 오도록 높이 보정
# 결과: data/processed/{name}_raw.npy (원본, T,33,3)
#       data/processed/{name}_target.npy (높이 보정, T,33,3), {name}_target.csv (Unity용)

import os
import sys
from glob import glob

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

VISUALIZE = True  # 마지막 파일을 Viser로 재생 (http://localhost:8080)


def load_raw_keypoints(npz_path):
    """p1 결과(.npz) → (T,33,3)"""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])

    frames = []
    for _, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x", "y", "z"]].to_numpy(dtype=np.float32)
        if pts.shape == (33, 3):
            frames.append(pts)
    return np.asarray(frames, dtype=np.float32)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """
    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])

    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq


def export_unity_csv(motion, output_path):
    """
    motion: (T,33,3)
    Export Unity-compatible CSV.
    """
    T, n_landmarks, _ = motion.shape
    rows = []
    for t in range(T):
        for landmark in range(n_landmarks):
            x, y, z = motion[t, landmark]
            rows.append([t, landmark, float(x), float(y), float(z), 1.0])

    df = pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"])

    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")


def main():
    # 수정 시간순 정렬 → 마지막(=가장 최근에 추출한 파일)이 시각화됨
    paths = sorted(glob(f"{RAW_KEYPOINTS_DIR}/*.npz"), key=os.path.getmtime)
    print(f"Found {len(paths)} raw keypoint files")

    base = None
    for path in paths:
        base = os.path.splitext(os.path.basename(path))[0]

        # 1) Load raw BlazePose sequence
        raw_seq = load_raw_keypoints(path)  # (T,33,3)
        raw_out_path = os.path.join(PROCESSED_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # 2) Create height-corrected target (GT)
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(PROCESSED_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        export_unity_csv(target_seq, os.path.join(PROCESSED_DIR, f"{base}_target.csv"))

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    if VISUALIZE and base is not None:
        from utils.viser_test import PoseViser
        vis = PoseViser(fps=60)
        raw = np.load(os.path.join(PROCESSED_DIR, f"{base}_target.npy"))
        print(raw.shape)
        vis.play_sequence(raw)


if __name__ == "__main__":
    main()
