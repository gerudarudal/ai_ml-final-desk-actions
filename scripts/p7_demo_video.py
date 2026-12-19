# scripts/p7_demo_video.py
# 기말 데모 영상: 학습에 쓰지 않은 테스트 영상 위에 Baseline MLP의 예측 라벨을 표시 (Week 15 슬라이드 11)
#
# 입력
#   data/raw_videos/youtube/<영상>          테스트 원본 영상 (레포에 없음)
#   data/youtube_list.csv                    split=test 이고 source=<영상> 인 줄 = 정답 구간
#   data/test_keypoints/<Class>/yt_<영상이름>_<시작초>.npz   p1_youtube.py가 뽑은 구간 키포인트
#   checkpoints/best_mlp.pth, data/dataset/labels.json      p3로 학습한 Baseline MLP
# 예측 방식 (p4와 같음)
#   검출된 프레임을 30프레임(1초) 창, 15프레임 간격으로 자름 → 창마다 softmax
#   화면 표시: 창이 끝나는 순간부터 다음 창까지 그 창의 예측 (실시간처럼, 미래 프레임을 쓰지 않음)
#   구간 최종 예측: 구간 전체 창의 확률 평균 (p4·p5와 같은 영상 단위 예측) → 마지막 요약 화면
# 출력 (results/demo/, mp4는 .gitignore로 레포에 안 올라감)
#   demo_<영상이름>.mp4        제목 → 구간마다 CLIP_SEC초 → 요약, H.264
#   capture_<번호>_<Class>.png  구간마다 한 장 (보고서용 캡처)
#
# 사용: python scripts/p7_demo_video.py [영상 파일 이름] [--hands]   (기본 test1_front.mp4)
#   --hands (평가 이후): Pose + 손가락 관절 + 휴대폰 위치 MLP (checkpoints/mlp_hands_phone.pth, p8 --save-model)
#           손 21점과 휴대폰 상자도 화면에 그림 → demo_<영상이름>_hands.mp4, capture_hands_<번호>_<Class>.png
#   몸 관절 33개(모델 입력)도 화면에 그림. 저장된 키포인트는 world 좌표(미터)라 화면에 찍을 수 없어서,
#   p1과 같은 설정의 MediaPipe Pose로 보여 줄 구간만 다시 검출해 화면 좌표를 얻는다
#   (results/demo/pose2d_<영상이름>.npz 에 저장해 두고 재사용). --no-skeleton 이면 그리지 않음
import csv
import json
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p3_train_mlp import ActionMLP  # noqa: E402  (학습과 같은 모델)

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
HANDS = "--hands" in sys.argv
SKELETON = "--no-skeleton" not in sys.argv
VIDEO = ARGS[0] if ARGS else "test1_front.mp4"
VIDEO_PATH = ROOT / "data" / "raw_videos" / "youtube" / VIDEO
LIST_PATH = ROOT / "data" / "youtube_list.csv"
MODEL_PATH = ROOT / "checkpoints" / ("mlp_hands_phone.pth" if HANDS else "best_mlp.pth")
MODEL_NAME = "MLP + 손가락·휴대폰 (seed 0)" if HANDS else "Baseline MLP"
TAG = "_hands" if HANDS else ""
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
OUT_DIR = ROOT / "results" / "demo"

SEQ, STRIDE, FPS = 30, 15, 30
CLIP_SEC = 12          # 구간마다 보여 줄 길이 (10구간 × 12초 = 2분)
LONG_SIDE = 1280       # 출력 영상의 긴 변 (세로 영상이면 720×1280)
KO = {"Phone": "휴대폰", "Sleeping": "졸기", "Stretching": "스트레칭", "Typing": "타이핑", "Writing": "필기"}
GREEN, RED, GRAY, WHITE = (60, 200, 90), (235, 70, 70), (170, 170, 170), (255, 255, 255)
FONT_PATH = Path("C:/Windows/Fonts/malgunbd.ttf")


def font(size):
    for p in [FONT_PATH, Path("C:/Windows/Fonts/malgun.ttf")]:
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def to_sec(t):
    parts = [float(x) for x in t.strip().split(":")]
    return sum(v * 60 ** i for i, v in enumerate(reversed(parts)))


def segments():
    """youtube_list.csv에서 이 영상의 테스트 구간 [(클래스, 시작초, 끝초)]"""
    with open(LIST_PATH, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f)
                if r["source"].strip() == VIDEO and r.get("split", "").strip() == "test"]
    return [(r["class"].strip(), to_sec(r["start"]), to_sec(r["end"])) for r in rows]


def load_frames(path):
    """npz → (구간 시작 기준 30fps 프레임 번호 (T,), 관절 (T,33,3)). 검출된 프레임만"""
    d = np.load(path, allow_pickle=True)["data"]
    idx = np.unique(d[:, 0]).astype(int)
    motion = np.zeros((len(idx), 33, 3), np.float32)
    pos = {f: i for i, f in enumerate(idx)}
    for row in d:
        motion[pos[int(row[0])], int(row[1])] = row[2:5]
    return idx, motion


def predict_segment(model, path):
    """창마다 (창이 끝나는 프레임 번호, softmax 확률). 창은 p2·p4와 같은 방식"""
    idx, motion = load_frames(path)
    feat = motion.reshape(len(motion), 99)
    if HANDS:  # p8_experiments와 같은 입력 (Pose 99 + 손 128 + 폰 7)
        import p8_experiments as p8
        feat = p8.make(*p8.load_segment(path, "test"), p8.SAVE_INPUT)
    starts = list(range(0, len(feat) - SEQ + 1, STRIDE))
    X = np.stack([feat[s:s + SEQ] for s in starts]).astype(np.float32)
    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(X)), 1).numpy()
    return [(int(idx[s + SEQ - 1]), p) for s, p in zip(starts, prob)]


def pose2d(cap, segs, size, src_fps):
    """구간마다 처음 CLIP_SEC초의 화면 좌표 관절 {구간 번호: (T,33,3) [x, y, visibility]} (없는 프레임은 NaN)"""
    cache = OUT_DIR / f"pose2d_{Path(VIDEO).stem}.npz"
    if cache.exists():
        d = np.load(cache)
        return {int(k): d[k] for k in d.files}
    import mediapipe as mp
    out = {}
    step = max(1, round(src_fps / FPS))
    for i, (cls, s0, s1) in enumerate(segs, 1):
        n = int(min(CLIP_SEC, s1 - s0) * FPS)
        arr = np.full((n, 33, 3), np.nan, np.float32)
        pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                      min_detection_confidence=0.5, min_tracking_confidence=0.5)  # p1과 같은 설정
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(s0 * src_fps)))
        for t in range(n):
            for _ in range(step):
                ok, frame = cap.read()
            if not ok:
                break
            r = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if r.pose_landmarks:
                arr[t] = [[lm.x, lm.y, lm.visibility] for lm in r.pose_landmarks.landmark]
        pose.close()
        out[i] = arr
        print(f"  몸 관절 화면 좌표: 구간 {i}/{len(segs)} {cls}", flush=True)
    np.savez_compressed(cache, **{str(k): v for k, v in out.items()})
    return out


POSE_LINKS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
              (24, 26), (26, 28), (15, 17), (15, 19), (15, 21), (16, 18), (16, 20), (16, 22), (17, 19), (18, 20),
              (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10)]


def draw_pose(frame, pts):
    """몸 관절 33개: 흰 선 + 분홍 점. visibility < 0.5(가려진 관절, 품질 기준과 같은 값)는 회색 빈 원"""
    if pts is None or np.isnan(pts[0, 0]):
        return frame
    H, W = frame.shape[:2]
    xy = (pts[:, :2] * [W, H]).astype(int)
    vis = pts[:, 2] >= 0.5
    for a, b in POSE_LINKS:
        col = (255, 255, 255) if vis[a] and vis[b] else (150, 150, 150)
        cv2.line(frame, tuple(xy[a]), tuple(xy[b]), (40, 40, 40), 5, cv2.LINE_AA)
        cv2.line(frame, tuple(xy[a]), tuple(xy[b]), col, 2, cv2.LINE_AA)
    for k in range(33):
        if vis[k]:
            cv2.circle(frame, tuple(xy[k]), 5, (180, 80, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(xy[k]), 5, (40, 40, 40), 1, cv2.LINE_AA)
        else:
            cv2.circle(frame, tuple(xy[k]), 5, (150, 150, 150), 2, cv2.LINE_AA)
    return frame


HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def draw_hands(frame, hp, t):
    """--hands: 그 프레임의 손 21점(노랑·하늘)과 휴대폰 상자(주황)를 그림. hp = 손·폰 npz"""
    if hp is None or t >= len(hp["frame"]):
        return frame
    H, W = frame.shape[:2]
    for k, col in enumerate([(0, 220, 255), (255, 200, 0)]):  # BGR: [0]=Left 노랑, [1]=Right 하늘
        if hp["hand_ok"][t, k] > 0:
            pts = (hp["hand"][t, k, :, :2] * [W, H]).astype(int)
            for a, b in HAND_LINKS:
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]), col, 2, cv2.LINE_AA)
            for q in pts:
                cv2.circle(frame, tuple(q), 3, col, -1, cv2.LINE_AA)
    sc, cx, cy, w, h = hp["phone"][t]
    if sc > 0:
        x0, y0, x1, y1 = int((cx - w / 2) * W), int((cy - h / 2) * H), int((cx + w / 2) * W), int((cy + h / 2) * H)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 140, 255), 3)
        cv2.putText(frame, f"phone {sc:.2f}", (x0, max(20, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2)
    return frame


def draw_overlay(frame, names, gt, win, seg_i, n_seg, clip_t):
    """frame(BGR) 위에 정답 / 1초 예측 / 확률 막대"""
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
    W, H = img.size
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rectangle([0, 0, W, 112], fill=(0, 0, 0, 170))
    d.rectangle([W - 330, 120, W - 10, 120 + 34 * len(names) + 16], fill=(0, 0, 0, 150))
    d.rectangle([0, H - 64, W, H], fill=(0, 0, 0, 150))
    img = Image.alpha_composite(img, layer)
    d = ImageDraw.Draw(img)
    f_big, f_mid, f_small = font(34), font(24), font(18)

    d.text((20, 12), f"정답: {KO[gt]} ({gt})", font=f_big, fill=WHITE)
    if win is None:
        d.text((20, 64), "예측: 판단 중… (첫 1초 = 30프레임이 모이는 중)", font=f_mid, fill=GRAY)
    else:
        p = win[1]
        k = int(p.argmax())
        ok = names[k] == gt
        col = GREEN if ok else RED
        d.text((20, 62), f"예측 (최근 1초): {KO[names[k]]} {p[k] * 100:.0f}%", font=f_big, fill=col)
        tag = "맞음" if ok else "틀림"
        tw = d.textlength(tag, font=f_mid)
        d.rounded_rectangle([W - tw - 50, 30, W - 20, 78], radius=8, fill=col)
        d.text((W - tw - 35, 38), tag, font=f_mid, fill=WHITE)
        for i, n in enumerate(names):  # 확률 막대
            y = 132 + 34 * i
            d.text((W - 318, y), KO[n], font=f_small, fill=WHITE)
            d.rectangle([W - 220, y + 4, W - 30, y + 22], outline=GRAY)
            d.rectangle([W - 220, y + 4, W - 220 + int(190 * p[i]), y + 22],
                        fill=(GREEN if n == gt else (RED if i == k else GRAY)))
    d.text((16, H - 58), "테스트 영상 (학습에 쓰지 않은 장소·옷·카메라 높이)", font=f_small, fill=WHITE)
    d.text((16, H - 32), f"{MODEL_NAME} · 1초 창, 0.5초마다 갱신 · 구간 {seg_i}/{n_seg}  {clip_t:4.1f}s",
           font=f_small, fill=WHITE)
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def card(size, lines, sec):
    """검은 배경 글자 화면 (제목·요약). lines = [(글자, 크기, 색)]"""
    W, H = size
    img = Image.new("RGB", size, (18, 22, 30))
    d = ImageDraw.Draw(img)
    y = (H - sum(s * 1.6 for _, s, _ in lines)) / 2
    for text, s, col in lines:
        f = font(s)
        d.text(((W - d.textlength(text, font=f)) / 2, y), text, font=f, fill=col)
        y += s * 1.6
    frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return [frame] * int(sec * FPS)


def main():
    if not VIDEO_PATH.exists():
        sys.exit(f"영상이 없습니다: {VIDEO_PATH}")
    labels = json.loads(LABEL_PATH.read_text(encoding="utf-8"))
    names = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    model = ActionMLP(input_size=SEQ * (234 if HANDS else 99), num_classes=len(names))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()

    segs = segments()
    stem = Path(VIDEO).stem
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sc = LONG_SIDE / max(w0, h0)
    size = (int(round(w0 * sc / 2)) * 2, int(round(h0 * sc / 2)) * 2)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"demo_{stem}{TAG}.mp4"
    writer = imageio_ffmpeg.write_frames(str(out_path), size, fps=FPS, codec="libx264",
                                         pix_fmt_out="yuv420p", quality=None, macro_block_size=2,
                                         output_params=["-crf", "27", "-preset", "medium"])
    writer.send(None)
    p2d = pose2d(cap, segs, size, src_fps) if SKELETON else {}
    send = lambda f: writer.send(np.ascontiguousarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))  # noqa: E731

    for f in card(size, [("책상 위 학습 행동 인식 데모", 40, WHITE),
                         (("MediaPipe 관절 33개 + 손가락 21점×2 + 휴대폰 위치 → 1초 창 → MLP" if HANDS
                           else "MediaPipe 3D 관절 33개 → 1초 창 → Baseline MLP"), 22, GRAY),
                         ("", 16, WHITE),
                         ("클래스 5개", 26, WHITE)]
                        + [(f"{KO[n]}  {n}", 28, WHITE) for n in names]
                        + [("", 16, WHITE),
                           ("학습에 쓰지 않은 테스트 영상", 22, GRAY),
                           ("초록 = 맞음, 빨강 = 틀림", 22, GRAY)], 5):
        send(f)

    summary = []
    for i, (cls, s0, s1) in enumerate(segs, 1):
        npz = ROOT / "data" / "test_keypoints" / cls / f"yt_{stem}_{int(s0)}.npz"
        wins = predict_segment(model, npz)
        final = np.mean([p for _, p in wins], axis=0)  # 구간 전체 평균 = p4·p5 영상 단위 예측
        summary.append((cls, s0, s1, names[int(final.argmax())], final.max()))

        hp = np.load(ROOT / "data" / "hand_keypoints" / "test" / cls / npz.name) if HANDS else None
        n_frames = int(min(CLIP_SEC, s1 - s0) * FPS)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(s0 * src_fps)))
        step = max(1, round(src_fps / FPS))
        captured = False
        for t in range(n_frames):  # t = 구간 시작 기준 30fps 프레임 번호 (키포인트와 같은 기준)
            frame = None
            for _ in range(step):
                ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            if SKELETON and i in p2d and t < len(p2d[i]):
                frame = draw_pose(frame, p2d[i][t])
            if HANDS:
                frame = draw_hands(frame, hp, t)
            done = [w for w in wins if w[0] <= t]
            out = draw_overlay(frame, names, cls, done[-1] if done else None, i, len(segs), t / FPS)
            send(out)
            if not captured and t >= n_frames * 2 // 3:
                cv2.imencode(".png", out)[1].tofile(str(OUT_DIR / f"capture{TAG}_{i:02d}_{cls}.png"))
                captured = True

    n_ok = sum(c == p for c, _, _, p, _ in summary)
    lines = [(f"구간별 최종 예측 · {n_ok}/{len(summary)} 정답", 32, WHITE),
             ("(구간 전체 1초 창의 확률 평균)", 20, GRAY), ("", 12, WHITE)]
    for c, s0, s1, p, conf in summary:
        mark = "O" if c == p else "X"
        lines.append((f"{mark}  정답 {KO[c]}  →  예측 {KO[p]} ({conf * 100:.0f}%)", 26, GREEN if c == p else RED))
    if HANDS:
        lines += [("", 12, WHITE), ("손이 안 보이는 구간(타이핑 1:38, 뒤로 기댄 졸기)은", 20, GRAY),
                  ("손 입력이 비어 여전히 틀리기 쉬움", 20, GRAY)]
    else:
        lines += [("", 12, WHITE), ("휴대폰은 손가락 움직임이 관절 데이터에", 20, GRAY),
                  ("남지 않아 필기 등과 혼동", 20, GRAY)]
    for f in card(size, lines, 7):
        send(f)

    writer.close()
    cap.release()
    print(f"저장: {out_path.relative_to(ROOT)}  ({n_ok}/{len(summary)} 구간 정답)")
    for c, s0, s1, p, conf in summary:
        print(f"  {'O' if c == p else 'X'} {c:<10} → {p:<10} {conf:.2f}  ({s0:.0f}–{s1:.0f}s)")


if __name__ == "__main__":
    main()
