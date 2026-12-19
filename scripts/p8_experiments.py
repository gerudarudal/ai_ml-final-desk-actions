# scripts/p8_experiments.py
# 평가 이후 추가 실험: Pose 33점에 손가락 관절·휴대폰 위치를 더하면 Phone 0/6이 나아지는가
#
# p6_experiments.py와 모두 같은 조건 (공정한 비교):
#   같은 구간·창(30프레임, 15간격), 같은 고정 val(data/val_split.json), 같은 테스트 10구간,
#   같은 학습 설정(p3: Adam 1e-3, batch 16, 30 epoch, val 최고 epoch), seed 0·1·2
# 바꾸는 것 = 입력만:
#   pose            Pose world 33×3 = 99           (p6의 mlp-all / cnn1d-all과 같음)
#   pose+hands      + 손가락 관절 2손×21×3(손 중심 미터 좌표 = 손가락 모양) + 손 검출 여부 2 = +128
#   pose+phone      + 휴대폰 [점수, 중심 x, y, 너비, 높이] + 휴대폰 중심~양 손목 화면 거리 2 = +7
#   pose+hands+phone
# 손·휴대폰은 p8_extract_hands_phone.py가 뽑은 data/hand_keypoints/<split>/<Class>/<같은 이름>.npz
# (Pose npz의 프레임 번호와 같은 30fps 번호 → Pose가 검출된 프레임만 골라 붙임. 못 찾은 손·휴대폰은 0)
#
# 출력: results/experiments/hands_phone/summary.md, summary.csv, per_class.csv, cm_<설정>.png
# 사용: python scripts/p8_experiments.py [--models mlp cnn1d]
#       python scripts/p8_experiments.py --save-model
#         → MLP Pose+손+폰을 seed 0으로 학습해 checkpoints/mlp_hands_phone.pth 저장 (p7 --hands 데모용)
#           seed는 미리 0으로 정함 (테스트 점수로 seed를 고르지 않음)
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
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import p2_create_dataset as p2  # noqa: E402
import p3_train_mlp as p3  # noqa: E402
import p6_experiments as p6  # noqa: E402  (같은 모델 정의)

HAND_ROOT = ROOT / "data" / "hand_keypoints"
OUT_DIR = ROOT / "results" / "experiments" / "hands_phone"
MODEL_OUT = ROOT / "checkpoints" / "mlp_hands_phone.pth"
SAVE_INPUT = "pose+hands+phone"
INPUTS = ["pose", "pose+hands", "pose+phone", "pose+hands+phone"]
SEEDS = [0, 1, 2]


def load_segment(pose_path, split):
    """Pose npz + 같은 이름의 손·휴대폰 npz → (T, 33×3) 포즈, (T, 128) 손, (T, 7) 휴대폰 (Pose 검출 프레임만)"""
    d = np.load(pose_path, allow_pickle=True)["data"]
    idx = np.unique(d[:, 0]).astype(int)
    pos = {f: i for i, f in enumerate(idx)}
    pose = np.zeros((len(idx), 33, 3), np.float32)
    for row in d:
        pose[pos[int(row[0])], int(row[1])] = row[2:5]
    h = np.load(HAND_ROOT / split / pose_path.parent.name / pose_path.name)
    idx = np.clip(np.searchsorted(h["frame"], idx), 0, len(h["frame"]) - 1)  # 같은 프레임 번호의 행
    hand = np.concatenate([h["hand_world"][idx].reshape(len(idx), -1), h["hand_ok"][idx]], 1)
    ph = h["phone"][idx]                                   # (T,5) 점수, cx, cy, w, h
    wrist = h["hand"][idx][:, :, 0, :2]                    # (T,2,2) 양손 손목 화면 좌표
    dist = np.linalg.norm(wrist - ph[:, None, 1:3], axis=-1)
    dist *= (ph[:, :1] > 0) * h["hand_ok"][idx]            # 휴대폰이나 손이 없으면 0
    phone = np.concatenate([ph, dist], 1)
    return pose.reshape(len(idx), -1), hand.astype(np.float32), phone.astype(np.float32)


def windows(feat):
    """(T,F) → (N,30,F), p2와 같은 창"""
    starts = range(0, len(feat) - p2.SEQ_LENGTH + 1, p2.STRIDE)
    w = [feat[s:s + p2.SEQ_LENGTH] for s in starts]
    return np.stack(w).astype(np.float32) if w else None


def make(pose, hand, phone, inp):
    parts = [pose] + ([hand] if "hands" in inp else []) + ([phone] if "phone" in inp else [])
    return np.concatenate(parts, 1)


def load_all():
    rng = np.random.default_rng(p2.SEED)
    class_dirs = sorted(p for p in p2.INPUT_DIR.iterdir() if p.is_dir())
    labels = {d.name: i for i, d in enumerate(class_dirs)}
    segs = {"train": [], "val": [], "test": []}  # (라벨, pose, hand, phone)
    for d in class_dirs:
        paths = sorted(d.glob("*.npz"))
        tr, va = p2.split_class(d, paths, rng)
        for split, ps in [("train", tr), ("val", va)]:
            segs[split] += [(labels[d.name], p.name, *load_segment(p, "train")) for p in ps]
    for p in sorted((ROOT / "data" / "test_keypoints").glob("*/*.npz")):
        segs["test"].append((labels[p.parent.name], f"{p.parent.name}/{p.name}", *load_segment(p, "test")))
    return labels, segs


def stack(segs, inp):
    X, y = [], []
    for c, _, pose, hand, phone in segs:
        w = windows(make(pose, hand, phone, inp))
        if w is not None:
            X.append(w)
            y += [c] * len(w)
    return np.concatenate(X), np.array(y, np.int64)


def run(model_name, inp, seed, labels, segs):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr, ytr = stack(segs["train"], inp)
    Xva, yva = stack(segs["val"], inp)
    model = p6.build(model_name, Xtr.shape[2], len(labels))
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                        batch_size=p3.BATCH_SIZE, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=p3.LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    best, best_state = -1.0, None
    for _ in range(p3.EPOCHS):
        model.train()
        for X, y in loader:
            opt.zero_grad()
            loss_fn(model(X), y).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            va = float((model(torch.from_numpy(Xva)).argmax(1).numpy() == yva).mean())
        if va > best:
            best, best_state = va, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    vt, vp, wt, wp = [], [], [], []
    with torch.no_grad():
        for c, _, pose, hand, phone in segs["test"]:
            w = windows(make(pose, hand, phone, inp))
            prob = torch.softmax(model(torch.from_numpy(w)), 1).numpy()
            vt.append(c)
            vp.append(int(prob.mean(0).argmax()))
            wt += [c] * len(prob)
            wp += prob.argmax(1).tolist()
    vt, vp = np.array(vt), np.array(vp)
    return {"val": best, "test": float((vt == vp).mean()), "win": float((np.array(wt) == np.array(wp)).mean()),
            "n_feat": Xtr.shape[2]}, vt, vp, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["mlp", "cnn1d"])
    ap.add_argument("--save-model", action="store_true")
    args = ap.parse_args()
    labels, segs = load_all()
    if args.save_model:
        r, vt, vp, model = run("mlp", SAVE_INPUT, 0, labels, segs)
        torch.save(model.state_dict(), MODEL_OUT)
        names = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]
        print(f"저장: {MODEL_OUT.relative_to(ROOT)}  (mlp {SAVE_INPUT}, seed 0, 입력 {r['n_feat']})  "
              f"val {r['val'] * 100:.1f}%  test {(vt == vp).sum()}/{len(vt)}")
        for t, q, (_, f, *_x) in zip(vt, vp, segs["test"]):
            print(f"  {'O' if t == q else 'X'} {f:<40} → {names[q]}")
        return
    names = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    print(f"구간: train {len(segs['train'])}, val {len(segs['val'])}, test {len(segs['test'])}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary, per_class = [], []
    for m in args.models:
        for inp in INPUTS:
            res, T, P = [], [], []
            for s in SEEDS:
                r, vt, vp, _ = run(m, inp, s, labels, segs)
                res.append(r)
                T += vt.tolist()
                P += vp.tolist()
            cm = confusion_matrix(T, P, labels=range(len(names)))
            name = f"{m}-{inp}"
            row = {"config": name, "n_feat": res[0]["n_feat"],
                   **{k: p6.fmt([r[k] for r in res]) for k in ["val", "test", "win"]}}
            summary.append(row)
            per_class.append({"config": name, **{n: f"{cm[i, i]}/{cm[i].sum()}" for i, n in enumerate(names)},
                              "total": f"{np.trace(cm)}/{cm.sum()}"})
            print(f"{name:<24} 입력 {row['n_feat']:>3}  val {row['val']:>12}  test {row['test']:>12}  창 {row['win']:>12}  "
                  + "  ".join(f"{n} {per_class[-1][n]}" for n in names), flush=True)
            fig, ax = plt.subplots(figsize=(6.5, 6))
            ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, cmap="Blues", colorbar=False)
            ax.set_title(f"{name} - test videos (3 seeds summed)")
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
            fig.tight_layout()
            fig.savefig(OUT_DIR / f"cm_{name.replace('+', '_')}.png", dpi=150)
            plt.close(fig)
    for fname, rows in [("summary.csv", summary), ("per_class.csv", per_class)]:
        with open(OUT_DIR / fname, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    md = ["| 설정 | 입력 차원 | val (%) | 테스트 구간 (%) | 테스트 창 (%) | " + " | ".join(names) + " |",
          "|---|---|---|---|---|" + "---|" * len(names)]
    for r, c in zip(summary, per_class):
        md.append(f"| {r['config']} | {r['n_feat']} | {r['val']} | {r['test']} | {r['win']} | "
                  + " | ".join(c[n] for n in names) + " |")
    (OUT_DIR / "summary.md").write_text("seed 0, 1, 2 평균 ± 표준편차, 클래스별은 테스트 구간 정답 수(3 seed 합)\n\n"
                                        + "\n".join(md) + "\n", encoding="utf-8")
    json.dump(labels, open(OUT_DIR / "labels.json", "w"), indent=2)
    print(f"저장: {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
