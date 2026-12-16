# scripts/p1_extract_local.py
# 기말 프로젝트: 직접 촬영한 영상에서 MediaPipe 3D 키포인트 추출
#
# 입력 (원본 영상, 레포에 올리지 않음)
#   data/videos/train/<Class>/*.mp4   학습·검증용 (p2가 영상 단위로 train/val 분리)
#   data/videos/test/<Class>/*.mp4    테스트용 (학습에 안 나온 사람·장소, 처음부터 분리)
# 출력 (교수님 p1_create_raw_keypoints.py 와 같은 형식: npz["data"] = [frame, landmark, x, y, z, visibility])
#   data/raw_keypoints/<Class>/<영상이름>.npz
#   data/test_keypoints/<Class>/<영상이름>.npz
#
# 교수님 코드와 다른 점 (Processing 과제에서 확인한 문제 대응)
#   1) fps 통일: 60fps 영상은 2프레임마다 1개만 써서 30fps로 맞춤
#      → 30프레임 창이 영상마다 항상 1초가 되도록 (안 맞추면 60fps 영상은 0.5초 창)
#   2) 영상마다 MediaPipe 트래커를 새로 만듦 → 앞 영상의 추적 상태가 다음 영상 첫 프레임에 섞이지 않음
#   3) 이미 추출한 영상은 건너뜀 (영상을 추가로 찍었을 때 새 영상만 처리). --force 로 전부 다시
#
# 사용: python scripts/p1_extract_local.py [--force]
import os
import sys
import argparse
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = ROOT / "data" / "videos"
OUT_DIRS = {"train": ROOT / "data" / "raw_keypoints", "test": ROOT / "data" / "test_keypoints"}
TARGET_FPS = 30
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}


def extract(video_path, start=None, end=None):
    """영상 1개 → (rows (N,6), 원본 fps, 사용한 프레임 수, 검출된 프레임 수)
    start, end: 초 단위 구간 (유튜브 영상에서 한 동작 구간만 쓸 때, p1_youtube.py). 없으면 영상 전체"""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    step = max(1, round(fps / TARGET_FPS))  # 60fps → 2, 30fps → 1
    first = int(round(start * fps)) if start else 0
    last = int(round(end * fps)) if end else None
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
    rows, src_idx, out_idx, detected = [], first, 0, 0
    while True:
        if last is not None and src_idx >= last:
            break
        ok, frame = cap.read()
        if not ok:
            break
        if src_idx % step == 0:
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                detected += 1
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    rows.append([out_idx, i, lm.x, -lm.y, lm.z, lm.visibility])  # y 반전: 교수님 코드와 동일
            out_idx += 1
        src_idx += 1
    cap.release()
    pose.close()
    return np.asarray(rows, dtype=np.float64), fps, out_idx, detected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="이미 추출한 영상도 다시 추출")
    args = ap.parse_args()

    videos = [(split, p) for split in OUT_DIRS for p in sorted((VIDEO_DIR / split).glob("*/*"))
              if p.suffix.lower() in VIDEO_EXT]
    if not videos:
        print(f"영상이 없습니다. {VIDEO_DIR}/train/<Class>/*.mp4 형태로 넣어 주세요.")
        return

    for split, path in videos:
        cls = path.parent.name
        out_dir = OUT_DIRS[split] / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{path.stem}.npz"
        if out_path.exists() and not args.force:
            print(f"[skip] {split}/{cls}/{path.name}")
            continue
        rows, fps, n, det = extract(path)
        if len(rows) == 0:
            print(f"[경고] 사람을 찾지 못함: {split}/{cls}/{path.name}")
            continue
        np.savez(out_path, data=rows, fps=fps)
        print(f"[{split}] {cls}/{path.name}: {fps:.0f}fps → {TARGET_FPS}fps, {n}프레임 "
              f"({n / TARGET_FPS:.1f}초), 검출 {det / n * 100:.0f}% → {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
