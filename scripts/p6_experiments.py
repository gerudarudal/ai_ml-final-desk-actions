# scripts/p6_experiments.py
# 기말 프로젝트 비교 실험: 모델 × 입력 관절 × 좌우 반전 증강, seed 3개 평균 ± 표준편차
#
# 공정한 비교를 위해 Baseline(p2 + p3)과 모두 같게 맞춤:
#   - 데이터: data/raw_keypoints/<Class>/ , train/val 분리는 p2와 똑같은 함수(p2.split_class) → 같은 영상이 같은 쪽
#             data/val_split.json이 있으면 val 영상 고정 (45° 영상 my1_diag 전체 = 클래스마다 1개, A/B 비교도 같은 val)
#             --random-val 이면 예전처럼 seed(42) 무작위 분리
#   - 창: 30프레임, 15프레임 간격 (p2)
#   - 학습: Adam lr 1e-3, batch 16, 30 epoch, CrossEntropy, val 정확도가 가장 높은 epoch 선택 (p3)
#   - 테스트: data/test_keypoints/<Class>/ 영상마다 모든 창의 softmax 평균 → 영상 단위 예측 (p4)
#             파일 이름에 "front"가 들어간 영상은 정면 각도 테스트로 따로 집계
#   어려운 조건 테스트: data/hard_test_keypoints/<Class>/ (학습과 구도가 다른 영상) → hard 열에 따로 집계
# 바꾸는 것 (실험 변수):
#   model  : mlp (p3 ActionMLP 그대로) / cnn1d / lstm
#   joints : all (33개, 99차원) / upper (상반신 0~22번, 69차원. 책상에 가려진 하체는 MediaPipe 추측값)
#   mirror : 학습 창을 좌우 반전(x 부호 + 좌우 관절 번호 교환)해 2배로 → 왼손잡이·반대쪽 대각선 대응
#   cw     : 클래스 가중치 CrossEntropy (가중치 = 전체 창 수 / (클래스 수 × 그 클래스 창 수))
#            → 창이 많은 Writing으로 몰아 찍는 현상 완화. val_bal_acc(클래스별 정확도 평균)도 같이 기록
#   norm   : 몸 기준 좌표 정규화 (normalize 함수). world 좌표는 축이 카메라 기준이라 촬영 각도가 바뀌면
#            같은 자세도 입력이 달라짐 → 어깨 중점 원점, 어깨선이 x축과 나란하도록 세로축 회전, 어깨 너비 1
#
# 출력 (results/experiments/):
#   runs.csv      실행 1번마다 val·test 정확도
#   summary.csv   설정별 seed 3개 평균 ± 표준편차  (+ summary.md 보고서용 표)
#   cm_<설정>.png 설정별 테스트 영상 혼동행렬 (seed 3개 합)
#
# 사용: python scripts/p6_experiments.py                 기본 6개 설정 (3 모델 × 2 관절)
#       python scripts/p6_experiments.py --mirror        + 좌우 반전 증강 설정 6개 추가
#       python scripts/p6_experiments.py --class-weight  + 클래스 가중치 설정 추가 (이름 끝 -cw)
#       python scripts/p6_experiments.py --norm          + 정규화 설정 추가 (이름 끝 -norm)
#       python scripts/p6_experiments.py --only mlp-all  특정 설정만
#       python scripts/p6_experiments.py --raw-dir data/variants/stretch_full --tag stretch_full
#           데이터 변형 비교(A/B): 학습 데이터 폴더만 바꾸고 결과는 results/experiments/<tag>/ 에 따로 저장
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import p2_create_dataset as p2  # noqa: E402  (같은 데이터 분리·창 만들기)
import p3_train_mlp as p3  # noqa: E402  (같은 Baseline 모델·학습 설정)

OUT_DIR = ROOT / "results" / "experiments"
TEST_DIR = ROOT / "data" / "test_keypoints"
HARD_DIR = ROOT / "data" / "hard_test_keypoints"  # 어려운 조건 테스트 (정식 테스트와 따로)
SEEDS = [0, 1, 2]
UPPER = list(range(23))  # 0~22: 얼굴, 어깨, 팔, 손
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20),
            (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]


# ----------------------------------------------------------------- 모델
class CNN1D(nn.Module):
    """시간축 1D 합성곱: 5프레임(약 0.17초) 필터로 짧은 동작 패턴(필기 획, 타건)을 찾고 전체 평균"""

    def __init__(self, n_feat, n_cls, ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_feat, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(ch, n_cls))

    def forward(self, x):  # x: (B, 30, F) → Conv1d는 (B, F, 30)
        return self.net(x.transpose(1, 2))


class LSTMNet(nn.Module):
    """프레임을 순서대로 읽는 LSTM, 마지막 hidden state로 분류"""

    def __init__(self, n_feat, n_cls, hid=64):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hid, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hid, n_cls))

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(h[-1])


def build(model, n_feat, n_cls):
    if model == "mlp":
        return p3.ActionMLP(input_size=p2.SEQ_LENGTH * n_feat, num_classes=n_cls)  # Baseline 그대로
    if model == "cnn1d":
        return CNN1D(n_feat, n_cls)
    if model == "lstm":
        return LSTMNet(n_feat, n_cls)
    raise ValueError(model)


# ----------------------------------------------------------------- 데이터
def windows(motion):
    """(T,33,3) → (N,30,33,3). p2.create_sequences와 같은 창"""
    seqs = p2.create_sequences(motion)
    return np.asarray(seqs, dtype=np.float32).reshape(-1, p2.SEQ_LENGTH, 33, 3) if seqs else None


def load_data():
    """p2.build_dataset과 같은 순서·seed로 train/val 영상 분리, 창은 관절 차원을 살려 둠"""
    rng = np.random.default_rng(p2.SEED)
    class_dirs = sorted(p for p in p2.INPUT_DIR.iterdir() if p.is_dir())
    labels = {d.name: i for i, d in enumerate(class_dirs)}
    data = {"train": [[], []], "val": [[], []]}  # [창 목록, 라벨 목록]
    val_files = {}
    for d in class_dirs:
        paths = sorted(list(d.glob("*.npz")) + list(d.glob("*.npy")))
        tr, va = p2.split_class(d, paths, rng)
        for split, ps in [("train", tr), ("val", va)]:
            for p in ps:
                w = windows(p2.load_raw_keypoints(p))
                if w is not None:
                    data[split][0].append(w)
                    data[split][1].extend([labels[d.name]] * len(w))
        val_files[d.name] = [p.name for p in va]
    print("val 영상:", val_files)
    out = {k: (np.concatenate(x), np.asarray(y, dtype=np.int64)) for k, (x, y) in data.items()}
    return labels, out, load_tests(TEST_DIR, labels), load_tests(HARD_DIR, labels)


def load_tests(folder, labels):
    """<folder>/<Class>/*.npz → [(파일, 클래스 번호, 창, 정면 여부)]"""
    tests = []
    for p in sorted(folder.glob("*/*")):
        if p.suffix.lower() in {".npz", ".npy"} and p.parent.name in labels:
            w = windows(p2.load_raw_keypoints(p))
            if w is not None:
                tests.append((f"{p.parent.name}/{p.name}", labels[p.parent.name], w, "front" in p.stem.lower()))
    return tests


def mirror(x):
    """좌우 반전: x좌표 부호 반전 + 왼쪽/오른쪽 관절 번호 교환. x: (N,30,33,3)"""
    m = x.copy()
    m[..., 0] *= -1
    a, b = zip(*LR_PAIRS)
    m[:, :, list(a) + list(b)] = m[:, :, list(b) + list(a)]
    return m


def normalize(x):
    """몸 기준 좌표. x: (N,30,33,3) MediaPipe world 좌표(미터, 골반 중심, p1에서 y는 위가 +)
    world 좌표는 위치·거리는 이미 제거돼 있지만 축이 '카메라 기준'이라, 카메라가 정면/45°/측면이면
    같은 자세도 몸이 돌아간 것처럼 입력됨 → 몸이 항상 카메라를 정면으로 보도록 돌려 놓음
    1) 원점: 프레임마다 두 어깨(11, 12) 중점. 책상에 가려 추측값인 골반 대신 잘 보이는 어깨 기준
    2) 회전: 창(30프레임) 어깨선의 수평 방향(x-z 평면 각도, 중앙값)만큼 세로축(y) 둘레로 되돌림
             → 어깨선이 항상 x축과 나란함 = 정면에서 본 자세. 창 안의 몸 돌림(동작)은 그대로 남음
    3) 크기: 창의 어깨 너비(3D, 중앙값)로 나눔 → 체격 차이 제거
    """
    x = x.copy()
    x -= ((x[:, :, 11] + x[:, :, 12]) / 2)[:, :, None]
    sh = x[:, :, 11] - x[:, :, 12]                                       # 오른쪽→왼쪽 어깨 (N,30,3)
    ang = np.median(np.arctan2(sh[..., 2], sh[..., 0]), axis=1)          # x-z 평면 각도 (N,)
    c, n = np.cos(ang)[:, None, None], np.sin(ang)[:, None, None]
    xx, zz = x[..., 0].copy(), x[..., 2].copy()
    x[..., 0], x[..., 2] = c * xx + n * zz, -n * xx + c * zz             # -ang 회전 → 어깨선이 +x 방향
    width = np.median(np.linalg.norm(sh, axis=-1), axis=1)
    x /= np.maximum(width, 1e-3)[:, None, None, None]
    return x.astype(np.float32)


def features(x, joints, norm=False):
    """(N,30,33,3) → (N,30,J*3)"""
    if norm:
        x = normalize(x)
    if joints == "upper":
        x = x[:, :, UPPER]
    return x.reshape(len(x), x.shape[1], -1)


# ----------------------------------------------------------------- 학습·평가
def accuracy(model, X, y, device):
    """(정확도, 클래스별 정확도 평균 = balanced accuracy)"""
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X).to(device)).argmax(1).cpu().numpy()
    bal = np.mean([(pred[y == c] == c).mean() for c in np.unique(y)])
    return float((pred == y).mean()), float(bal)


def class_weights(y, n_cls):
    """sklearn 'balanced'와 같은 식: N / (K × n_c)"""
    cnt = np.bincount(y, minlength=n_cls).astype(np.float32)
    return torch.tensor(len(y) / (n_cls * np.maximum(cnt, 1)), dtype=torch.float32)


def run(cfg, seed, labels, data, tests, hard, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    (Xtr, ytr), (Xva, yva) = data["train"], data["val"]
    if cfg["mirror"]:
        Xtr, ytr = np.concatenate([Xtr, mirror(Xtr)]), np.concatenate([ytr, ytr])
    Xtr, Xva = features(Xtr, cfg["joints"], cfg["norm"]), features(Xva, cfg["joints"], cfg["norm"])
    model = build(cfg["model"], Xtr.shape[2], len(labels)).to(device)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                        batch_size=p3.BATCH_SIZE, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=p3.LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(ytr, len(labels)).to(device) if cfg["cw"] else None)

    best_val, best_bal, best_state, best_epoch = -1.0, 0.0, None, 0
    for epoch in range(p3.EPOCHS):
        model.train()
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            opt.zero_grad()
            loss_fn(model(X), y).backward()
            opt.step()
        va, bal = accuracy(model, Xva, yva, device)
        if va > best_val:  # p3와 같은 기준: val 정확도 최고 epoch
            best_val, best_bal, best_epoch = va, bal, epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()

    vt, vp, wt, wp, front = predict(model, tests, cfg, device)
    acc = lambda m: float((vt[m] == vp[m]).mean()) if m.any() else float("nan")  # noqa: E731
    ht, hp, hwt, hwp, _ = predict(model, hard, cfg, device)
    return {"val_acc": best_val, "val_bal_acc": best_bal, "best_epoch": best_epoch,
            "test_video_acc": acc(np.ones_like(front)), "test_diag_acc": acc(~front), "test_front_acc": acc(front),
            "test_window_acc": float((np.array(wt) == np.array(wp)).mean()) if wt else float("nan"),
            "hard_video_acc": float((ht == hp).mean()) if len(ht) else float("nan"),
            "hard_window_acc": float((np.array(hwt) == np.array(hwp)).mean()) if hwt else float("nan"),
            "params": sum(p.numel() for p in model.parameters())}, (vt, vp)


def predict(model, tests, cfg, device):
    """영상마다 모든 창 softmax 평균 → 영상 예측 (p4와 같음). 영상·창 단위 정답/예측 반환"""
    vt, vp, wt, wp, front = [], [], [], [], []
    with torch.no_grad():
        for name, c, w, is_front in tests:
            prob = torch.softmax(model(torch.from_numpy(features(w, cfg["joints"], cfg["norm"])).to(device)), 1).cpu().numpy()
            vt.append(c)
            vp.append(int(prob.mean(0).argmax()))
            wt += [c] * len(prob)
            wp += prob.argmax(1).tolist()
            front.append(is_front)
    return np.array(vt), np.array(vp), wt, wp, np.array(front, dtype=bool)


def fmt(vals):
    vals = [v for v in vals if not np.isnan(v)]
    return f"{np.mean(vals) * 100:.1f} ± {np.std(vals) * 100:.1f}" if vals else "–"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirror", action="store_true", help="좌우 반전 증강 설정도 실행")
    ap.add_argument("--class-weight", action="store_true", help="클래스 가중치 설정도 실행 (이름 끝 -cw)")
    ap.add_argument("--norm", action="store_true", help="몸 기준 좌표 정규화 설정도 실행 (이름 끝 -norm)")
    ap.add_argument("--random-val", action="store_true", help="val_split.json 무시하고 예전 무작위 분리")
    ap.add_argument("--only", nargs="*", help="실행할 설정 이름 (예: mlp-all cnn1d-upper)")
    ap.add_argument("--raw-dir", help="학습 키포인트 폴더 (기본 data/raw_keypoints). 데이터 변형 A/B 비교용")
    ap.add_argument("--tag", help="결과를 results/experiments/<tag>/ 에 따로 저장")
    args = ap.parse_args()
    global OUT_DIR
    if args.raw_dir:
        p2.INPUT_DIR = (ROOT / args.raw_dir).resolve()  # load_data가 p2.INPUT_DIR을 읽음
        print(f"학습 데이터: {p2.INPUT_DIR}")
    if args.tag:
        OUT_DIR = OUT_DIR / args.tag
    if args.random_val:
        p2.VAL_SPLIT_PATH = ROOT / "__no_val_split__.json"

    configs = [{"model": m, "joints": j, "mirror": False, "cw": False, "norm": False} for m in ["mlp", "cnn1d", "lstm"] for j in ["all", "upper"]]
    if args.mirror:
        configs += [dict(c, mirror=True) for c in configs]
    if args.class_weight:
        configs += [dict(c, cw=True) for c in configs]
    if args.norm:
        configs += [dict(c, norm=True) for c in configs]
    for c in configs:
        c["name"] = f"{c['model']}-{c['joints']}" + ("-mirror" if c["mirror"] else "") + ("-cw" if c["cw"] else "") + ("-norm" if c["norm"] else "")
    if args.only:
        configs = [c for c in configs if c["name"] in args.only]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels, data, tests, hard = load_data()
    names = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    print(f"클래스 {names}")
    print(f"창 수: train {len(data['train'][1])}, val {len(data['val'][1])} / 테스트 영상 {len(tests)}개 "
          f"(정면 {sum(t[3] for t in tests)}개) / 어려운 조건 테스트 {len(hard)}개\n")
    if not tests:
        print("[주의] 테스트 영상이 없어 val 정확도만 비교합니다.\n")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs, summary = [], []
    for cfg in configs:
        res, cm_true, cm_pred = [], [], []
        for seed in SEEDS:
            r, (vt, vp) = run(cfg, seed, labels, data, tests, hard, device)
            res.append(r)
            cm_true += vt.tolist()
            cm_pred += vp.tolist()
            runs.append({"config": cfg["name"], "seed": seed, **{k: round(v, 4) if isinstance(v, float) else v
                                                                  for k, v in r.items()}})
        row = {"config": cfg["name"], "params": res[0]["params"],
               **{k: fmt([r[k] for r in res]) for k in
                  ["val_acc", "val_bal_acc", "test_video_acc", "test_diag_acc", "test_front_acc", "test_window_acc",
                   "hard_video_acc", "hard_window_acc"]}}
        summary.append(row)
        print(f"{cfg['name']:<24} val {row['val_acc']:>12} (균형 {row['val_bal_acc']})  test {row['test_video_acc']:>12}  "
              f"(대각 {row['test_diag_acc']}, 정면 {row['test_front_acc']})  창 {row['test_window_acc']}  "
              f"hard {row['hard_video_acc']}")
        if cm_true:  # seed 3개 합친 혼동행렬
            fig, ax = plt.subplots(figsize=(1.3 * len(names) + 2.5, 1.3 * len(names) + 2))
            ConfusionMatrixDisplay.from_predictions(cm_true, cm_pred, labels=range(len(names)), display_labels=names,
                                                    ax=ax, cmap="Blues", colorbar=False)
            ax.set_title(f"{cfg['name']} - test videos (3 seeds summed)")
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
            fig.tight_layout()
            fig.savefig(OUT_DIR / f"cm_{cfg['name']}.png", dpi=150)
            plt.close(fig)

    for fname, rows in [("runs.csv", runs), ("summary.csv", summary)]:
        with open(OUT_DIR / fname, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    md = ["| 설정 | 파라미터 | val (%) | val 균형 (%) | test 영상 (%) | test 대각 (%) | test 정면 (%) | test 창 (%) "
          "| 어려운 조건 영상 (%) | 어려운 조건 창 (%) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['config']} | {r['params']:,} | {r['val_acc']} | {r['val_bal_acc']} | {r['test_video_acc']} | {r['test_diag_acc']} | "
           f"{r['test_front_acc']} | {r['test_window_acc']} | {r['hard_video_acc']} | {r['hard_window_acc']} |"
           for r in summary]
    (OUT_DIR / "summary.md").write_text("seed 0, 1, 2 평균 ± 표준편차\n\n" + "\n".join(md) + "\n", encoding="utf-8")
    with open(OUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)
    print(f"\n저장: {OUT_DIR.relative_to(ROOT)}/summary.md, summary.csv, runs.csv, cm_*.png")


if __name__ == "__main__":
    main()
