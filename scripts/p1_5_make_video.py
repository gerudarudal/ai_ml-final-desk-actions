# scripts/p1_5_make_video.py
# Unity 비교 재생 프레임(PNG) → 비교 영상(mp4)
#
# 입력 : <Unity 프로젝트>/Recordings/{clip}/0000.png ...   (MotionCompareTools.RenderAllClips 또는 Play 중 녹화)
#        data/raw_videos/{clip}.mp4                       (원본 영상, 왼쪽에 함께 표시)
# 출력 : results/processing/video/{clip}_compare.mp4       [원본 영상 | RAW · PROVIDED · OURS]
#        results/processing/video/{clip}_still_XXXX.png    보고서용 캡처
#
# 원본 영상은 처리 데이터와 같은 30fps가 되도록 프레임을 맞춰 붙임 (60fps 영상은 2프레임마다 1장)

import os
import sys
import argparse
from glob import glob

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_REC = os.path.normpath(os.path.join(
    ROOT, "..", "..", "..", "AI_ML_Unity_Final", "UnityProject", "Recordings"))
VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
OUT_DIR = os.path.join(ROOT, "results", "processing", "video")
FPS = 30


def put_text(img, text, org, scale=0.8, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def make_video(clip, rec_dir, stills=(0.25, 0.5, 0.75)):
    frames = sorted(glob(os.path.join(rec_dir, clip, "*.png")))
    if not frames:
        print(f"[skip] {clip}: no frames in {os.path.join(rec_dir, clip)}")
        return
    first = cv2.imread(frames[0])
    H, W = first.shape[:2]

    cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, f"{clip}.mp4"))
    vfps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
    step = max(1, int(round(vfps / FPS))) if vfps > 0 else 1
    vid_w = 0
    if cap.isOpened():
        vw, vh = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        vid_w = int(round(vw * H / vh))

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{clip}_compare.mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (vid_w + W, H))
    still_idx = {int(len(frames) * s) for s in stills}

    for i, fp in enumerate(frames):
        unity = cv2.imread(fp)
        canvas = np.zeros((H, vid_w + W, 3), np.uint8)
        if vid_w:
            vframe = None
            for _ in range(step):  # 30fps 기준으로 원본 프레임 맞추기
                ok, fr = cap.read()
                if ok:
                    vframe = fr
            if vframe is not None:
                canvas[:, :vid_w] = cv2.resize(vframe, (vid_w, H))
            put_text(canvas, "VIDEO", (14, 36))
        canvas[:, vid_w:] = unity
        put_text(canvas, f"{clip}   frame {i + 1}/{len(frames)}", (vid_w + 14, H - 18), 0.7)
        writer.write(canvas)
        if i in still_idx:
            cv2.imwrite(os.path.join(OUT_DIR, f"{clip}_still_{i:04d}.png"), canvas)

    writer.release()
    cap.release()
    print(f"saved {out_path}  ({len(frames)} frames)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", default=DEFAULT_REC, help="Unity Recordings 폴더")
    ap.add_argument("--clips", nargs="*", default=["dance1_xia", "dance2_school", "dance3_cathcovs"])
    a = ap.parse_args()
    for clip in a.clips:
        make_video(clip, a.rec)


if __name__ == "__main__":
    main()
