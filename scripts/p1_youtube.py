# scripts/p1_youtube.py
# 기말 프로젝트: 유튜브 영상의 "한 동작 구간"만 키포인트로 추출 + 품질 검사
#
# 입력: data/youtube_list.csv  (한 줄 = 구간 1개)
#   class,source,start,end,angle,split
#   Writing,https://youtu.be/xxxx,03:20,04:10,diag,train
#   Typing,my_video.mp4,0:05,0:45,front,train      ← 직접 받은 파일이면 data/raw_videos/youtube/ 안의 파일 이름
#     class : Phone / Sleeping / Stretching / Typing / Writing (폴더 이름과 같게)
#     start/end : "분:초" 또는 초. 그 동작만 하는 구간
#     angle : front / diag / side (기록용, 결과 분석에 사용)
#     split : train(기본) / test / hard (어려운 조건 테스트: 학습과 구도가 다른 영상, 따로 채점)
# 출력:
#   data/raw_videos/youtube/<영상ID>_<시작초>_<끝초>.mp4   (그 구간만 받은 영상, GitHub에 안 올림)
#   data/raw_keypoints/<Class>/yt_<영상ID>_<시작초>.npz   (split=test면 data/test_keypoints/, hard면 data/hard_test_keypoints/)
#   data/youtube_quality.csv                       구간별 검출률·손목/어깨 visibility → 기준 미달 구간 확인
#
# 사용: python scripts/p1_youtube.py [--force]
# 이미 추출한 구간은 건너뜀. 다운로드: yt-dlp(구간만) + node(유튜브 서명 해석) + imageio-ffmpeg 필요.
#   최신 yt-dlp는 Python 3.10 이상 → ai_ml(3.9)과 따로 설치했다면 환경변수 YTDLP에 그 yt-dlp 경로를 지정.
# 다운로드가 막히면 영상을 직접 받아 data/raw_videos/youtube/ 에 넣고 source 칸에 파일 이름을 적으면 됨.
import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p1_extract_local import TARGET_FPS, extract  # noqa: E402  (30fps 통일, 영상마다 새 트래커)

LIST_PATH = ROOT / "data" / "youtube_list.csv"
VIDEO_DIR = ROOT / "data" / "raw_videos" / "youtube"
OUT_DIRS = {"train": ROOT / "data" / "raw_keypoints", "test": ROOT / "data" / "test_keypoints",
            "hard": ROOT / "data" / "hard_test_keypoints"}  # hard: 구도가 나쁜 영상, 정식 테스트와 따로 채점
QUALITY_PATH = ROOT / "data" / "youtube_quality.csv"
CLASSES = {"Phone", "Sleeping", "Stretching", "Typing", "Writing"}

# 품질 기준 (미달이면 경고만, 쓸지 말지는 직접 판단)
MIN_DETECT = 0.90      # 사람 검출 프레임 비율
MIN_VIS = 0.50         # 어깨·팔꿈치·손목 평균 visibility
MIN_SECONDS = 10       # 구간 길이
UPPER_LIMBS = [11, 12, 13, 14, 15, 16]  # 어깨, 팔꿈치, 손목


def to_seconds(t):
    t = str(t).strip()
    if not t:
        return None
    if ":" in t:
        parts = [float(p) for p in t.split(":")]
        sec = 0.0
        for p in parts:
            sec = sec * 60 + p
        return sec
    return float(t)


def video_id(source):
    m = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", source)
    return m.group(1) if m else Path(source).stem


def ytdlp_cmd():
    """yt-dlp 실행 명령. 환경변수 YTDLP > PATH의 yt-dlp > 현재 파이썬의 yt_dlp 모듈 순서"""
    if os.environ.get("YTDLP"):
        return [os.environ["YTDLP"]]
    if shutil.which("yt-dlp"):
        return ["yt-dlp"]
    return [sys.executable, "-m", "yt_dlp"]


def get_video(source, start=None, end=None):
    """URL이면 필요한 구간만 내려받고(한 번만) (경로, 구간 시작, 구간 끝)을 돌려줌.
    파일 이름이면 data/raw_videos/youtube/ 에서 찾고 시작·끝은 그대로 사용."""
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    if not source.startswith("http"):
        path = VIDEO_DIR / source
        if not path.exists():
            raise FileNotFoundError(f"{path} 가 없습니다")
        return path, start, end
    # 2~5시간짜리 study-with-me 영상 전체를 받지 않도록 구간만 받음 (yt-dlp --download-sections)
    # pytubefix는 2026-12 기준 유튜브 차단(서명 오류, 403)으로 받지 못해 yt-dlp로 바꿈
    s0, s1 = int(start or 0), int(end) if end else None
    path = VIDEO_DIR / f"{video_id(source)}_{s0}_{s1 or 'end'}.mp4"
    if path.exists():
        return path, None, None
    import imageio_ffmpeg  # yt-dlp가 구간을 자를 때 쓰는 ffmpeg
    cmd = ytdlp_cmd() + [
        "--quiet", "--no-warnings", "--js-runtimes", "node",
        "--ffmpeg-location", imageio_ffmpeg.get_ffmpeg_exe(),
        # OpenCV가 읽을 수 있는 H.264(avc1), 720p 이하, 소리 없이
        "-f", "bv*[vcodec^=avc1][height<=720]/bv*[height<=720]",
        "--download-sections", f"*{s0}-{s1 if s1 else 'inf'}", "--force-keyframes-at-cuts",
        "-o", str(path), source,
    ]
    print(f"  다운로드: {path.name}")
    subprocess.run(cmd, check=True)
    return path, None, None  # 받은 파일이 이미 그 구간


def quality(rows, n_frames, detected):
    """검출률, 상반신 팔 관절 평균 visibility"""
    det = detected / n_frames if n_frames else 0.0
    if len(rows) == 0:
        return det, 0.0
    lm = rows[:, 1].astype(int)
    vis = rows[np.isin(lm, UPPER_LIMBS), 5].mean()
    return det, float(vis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="이미 추출한 구간도 다시 추출")
    args = ap.parse_args()

    if not LIST_PATH.exists():
        sys.exit(f"{LIST_PATH} 가 없습니다. 헤더: class,source,start,end,angle,split")
    with open(LIST_PATH, newline="", encoding="utf-8-sig") as f:
        items = [r for r in csv.DictReader(f) if r.get("class", "").strip() and not r["class"].startswith("#")]

    report = []
    for r in items:
        cls, source = r["class"].strip(), r["source"].strip()
        split = (r.get("split") or "train").strip() or "train"
        start, end = to_seconds(r.get("start", "")), to_seconds(r.get("end", ""))
        tag = f"{cls} {source} {r.get('start', '')}-{r.get('end', '')}"
        if cls not in CLASSES or split not in OUT_DIRS:
            print(f"[건너뜀] 클래스/split 오류: {tag}")
            continue
        out = OUT_DIRS[split] / cls / f"yt_{video_id(source)}_{int(start or 0)}.npz"
        if out.exists() and not args.force:
            print(f"[skip] {out.relative_to(ROOT)}")
            continue
        try:
            path, s, e_ = get_video(source, start, end)
        except Exception as e:  # 다운로드 실패 (차단, 비공개 영상 등)
            print(f"[실패] {tag}: {e}")
            report.append({"file": "", "class": cls, "source": source, "status": f"download failed: {e}"})
            continue
        rows, fps, n, det = extract(path, s, e_)
        d, v = quality(rows, n, det)
        sec = n / TARGET_FPS
        warn = [w for w, bad in [(f"검출 {d:.0%}", d < MIN_DETECT), (f"팔 visibility {v:.2f}", v < MIN_VIS),
                                 (f"{sec:.0f}초", sec < MIN_SECONDS)] if bad]
        if len(rows):
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out, data=rows, fps=fps)
        status = "ok" if not warn else "check: " + ", ".join(warn)
        print(f"[{split}] {cls}: {sec:.0f}초, 검출 {d:.0%}, 팔 visibility {v:.2f} → {status}")
        report.append({"file": str(out.relative_to(ROOT)) if len(rows) else "", "class": cls, "source": source,
                       "start": r.get("start", ""), "end": r.get("end", ""), "angle": r.get("angle", ""),
                       "split": split, "fps": round(fps, 1), "seconds": round(sec, 1),
                       "detect_rate": round(d, 3), "arm_visibility": round(v, 3), "status": status})

    if report:
        old = []
        if QUALITY_PATH.exists():  # 이전 결과에 이어서 기록 (같은 파일은 새 결과로 교체)
            with open(QUALITY_PATH, newline="", encoding="utf-8-sig") as f:
                new_files = {x["file"] for x in report}
                old = [x for x in csv.DictReader(f) if x.get("file") not in new_files]
        keys = ["file", "class", "source", "start", "end", "angle", "split", "fps", "seconds",
                "detect_rate", "arm_visibility", "status"]
        with open(QUALITY_PATH, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(old + report)
        print(f"\n품질 기록: {QUALITY_PATH.relative_to(ROOT)}  (기준: 검출 ≥ {MIN_DETECT:.0%}, "
              f"팔 visibility ≥ {MIN_VIS}, {MIN_SECONDS}초 이상)")


if __name__ == "__main__":
    main()
