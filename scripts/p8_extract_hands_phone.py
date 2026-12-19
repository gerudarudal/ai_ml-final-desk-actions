# scripts/p8_extract_hands_phone.py
# 평가 이후 추가 실험: 손가락 관절(MediaPipe Hands)과 휴대폰 위치(물체 검출)를 구간마다 추출
#
# 왜: 테스트에서 Phone 0/6. 필기·타이핑·휴대폰은 몸 자세가 거의 같고 차이는 손가락 움직임과 휴대폰인데,
#     Pose 33점에는 손가락이 손목·손끝 몇 점뿐이고 물체 정보는 없음 → 이 두 정보를 따로 뽑아 입력에 더해 봄
#
# 입력: data/youtube_list.csv (p1_youtube.py와 같은 구간, '#' 줄은 건너뜀), data/raw_videos/youtube/ 영상
# 출력: data/hand_keypoints/<split>/<Class>/yt_<영상ID>_<시작초>.npz  (Pose npz와 같은 이름 → 프레임 번호로 맞춤)
#   frame       (T,)        구간 시작 기준 30fps 프레임 번호 (p1과 같은 리샘플)
#   hand        (T,2,21,3)  손 관절, 화면 좌표(x, y는 0~1, z는 손목 기준 깊이). [0]=Left, [1]=Right (MediaPipe 판정)
#   hand_world  (T,2,21,3)  손 관절, 미터 단위·손 중심 좌표 (손가락 모양)
#   hand_ok     (T,2)       손 검출 여부
#   phone       (T,5)       [점수, 중심 x, 중심 y, 너비, 높이] (화면 0~1, 못 찾으면 0). PHONE_EVERY 프레임마다 검출
#   data/hand_quality.csv   구간별 손·휴대폰 검출률
#
# 사용: python scripts/p8_extract_hands_phone.py [--split train|test|hard] [--part 0 --parts 2] [--force]
import argparse
import csv
import sys
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p1_youtube import LIST_PATH, get_video, to_seconds, video_id  # noqa: E402

TARGET_FPS = 30
PHONE_EVERY = 2  # 휴대폰 검출은 2프레임마다 (0.067초, 느린 물체라 충분), 사이 프레임은 앞 값 유지
OUT_ROOT = ROOT / "data" / "hand_keypoints"
QUALITY_PATH = ROOT / "data" / "hand_quality.csv"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/object_detector/"
             "efficientdet_lite0/float32/1/efficientdet_lite0.tflite")
MODEL_PATH = ROOT / "checkpoints" / "efficientdet_lite0.tflite"  # COCO 80종 물체 검출, 'cell phone' 포함


def phone_detector():
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"물체 검출 모델 다운로드: {MODEL_PATH.name}")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    opts = mp.tasks.vision.ObjectDetectorOptions(
        # Windows에서 model_asset_path는 site-packages 기준 상대 경로로 붙어 실패 → 파일 내용을 직접 넘김
        base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes()),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        score_threshold=0.2, max_results=1, category_allowlist=["cell phone"])
    return mp.tasks.vision.ObjectDetector.create_from_options(opts)


def extract(path, start=None, end=None):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    step = max(1, round(fps / TARGET_FPS))
    first = int(round(start * fps)) if start else 0
    last = int(round(end * fps)) if end else None
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=1,
                                     min_detection_confidence=0.5, min_tracking_confidence=0.5)
    det = phone_detector()
    H, HW, OK, PH = [], [], [], []
    src, out, last_phone = first, 0, np.zeros(5, np.float32)
    while True:
        if last is not None and src >= last:
            break
        ok, frame = cap.read()
        if not ok:
            break
        if src % step == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h = np.zeros((2, 21, 3), np.float32)
            hw = np.zeros((2, 21, 3), np.float32)
            hok = np.zeros(2, np.float32)
            r = hands.process(rgb)
            if r.multi_hand_landmarks:
                for lms, wlms, hd in zip(r.multi_hand_landmarks, r.multi_hand_world_landmarks, r.multi_handedness):
                    k = 0 if hd.classification[0].label == "Left" else 1
                    if hok[k]:  # 같은 쪽이 두 번 나오면 첫 번째만
                        continue
                    h[k] = [[p.x, p.y, p.z] for p in lms.landmark]
                    hw[k] = [[p.x, p.y, p.z] for p in wlms.landmark]
                    hok[k] = 1
            if out % PHONE_EVERY == 0:
                res = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                           int(out * 1000 / TARGET_FPS))
                last_phone = np.zeros(5, np.float32)
                if res.detections:
                    d = res.detections[0]
                    b = d.bounding_box
                    Hh, Ww = rgb.shape[:2]
                    last_phone = np.array([d.categories[0].score, (b.origin_x + b.width / 2) / Ww,
                                           (b.origin_y + b.height / 2) / Hh, b.width / Ww, b.height / Hh], np.float32)
            H.append(h)
            HW.append(hw)
            OK.append(hok)
            PH.append(last_phone)
            out += 1
        src += 1
    cap.release()
    hands.close()
    det.close()
    return dict(frame=np.arange(out), hand=np.array(H), hand_world=np.array(HW),
                hand_ok=np.array(OK), phone=np.array(PH))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test", "hard"], help="이 split만")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1, help="여러 프로세스로 나눠 돌릴 때")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    with open(LIST_PATH, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("class", "").strip() and not r["class"].startswith("#")]
    if args.split:
        rows = [r for r in rows if (r.get("split") or "train").strip() == args.split]
    rows = rows[args.part::args.parts]

    for r in rows:
        cls, source = r["class"].strip(), r["source"].strip()
        split = (r.get("split") or "train").strip() or "train"
        start, end = to_seconds(r.get("start", "")), to_seconds(r.get("end", ""))
        out = OUT_ROOT / split / cls / f"yt_{video_id(source)}_{int(start or 0)}.npz"
        if out.exists() and not args.force:
            print(f"[skip] {out.relative_to(ROOT)}")
            continue
        path, s, e = get_video(source, start, end)
        d = extract(path, s, e)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **d)
        hand_rate = d["hand_ok"].max(1).mean() if len(d["frame"]) else 0.0
        both_rate = d["hand_ok"].min(1).mean() if len(d["frame"]) else 0.0
        phone_rate = (d["phone"][:, 0] > 0).mean() if len(d["frame"]) else 0.0
        msg = (f"[{split}] {cls} {out.name}: {len(d['frame']) / TARGET_FPS:.0f}초, 손 1개 이상 {hand_rate:.0%}, "
               f"양손 {both_rate:.0%}, 휴대폰 {phone_rate:.0%}")
        print(msg, flush=True)
        new = not QUALITY_PATH.exists()
        with open(QUALITY_PATH, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["split", "class", "file", "seconds", "hand_any", "hand_both", "phone"])
            w.writerow([split, cls, out.name, round(len(d["frame"]) / TARGET_FPS, 1),
                        round(hand_rate, 3), round(both_rate, 3), round(phone_rate, 3)])


if __name__ == "__main__":
    main()
