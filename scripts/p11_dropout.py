# -*- coding: utf-8 -*-
# scripts/p11_dropout.py
# 평가 이후 추가 실험 4: Baseline MLP의 과적합을 dropout으로 줄이면 검증·테스트가 오르는가
#
# 진단: Baseline MLP는 학습 99.7% / 검증 56.0% (보고서 8쪽). 학습 창을 거의 외우고 다른 영상에는 일반화하지 못함.
#   MLP는 30×99 = 2970개 값을 모두 연결하는 388,869개 파라미터라 3126개 학습 창에 비해 크다.
# 바꾼 것 (하나): ActionMLP의 두 은닉층 ReLU 뒤에 Dropout(0.5)를 넣음. 0.5는 테스트를 보기 전에 정한 흔한 값
# 나머지는 모두 같음: Pose 33점(99), 같은 창·고정 val·테스트 10구간, p3 학습 설정(Adam 1e-3, batch 16, 30 epoch,
#   val 최고 epoch), seed 0·1·2 → dropout=0 행이 p6 mlp-all, p8 pose와 같은 숫자
# 학습 정확도는 고른 epoch의 모델로 학습 창 전체를 eval 모드(dropout 끔)에서 다시 잰 값
#
# 출력: results/experiments/dropout/summary.md, summary.csv
# 사용: python scripts/p11_dropout.py
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import p2_create_dataset as p2  # noqa: E402
import p3_train_mlp as p3  # noqa: E402
import p6_experiments as p6  # noqa: E402
import p8_experiments as p8  # noqa: E402

OUT_DIR = ROOT / "results" / "experiments" / "dropout"
P_DROPOUT = 0.5


def build(n_feat, n_cls, p):
    """p=0이면 p3.ActionMLP 그대로, 아니면 같은 구조에 은닉층마다 Dropout(p)"""
    if p == 0:
        return p3.ActionMLP(input_size=p2.SEQ_LENGTH * n_feat, num_classes=n_cls)
    return nn.Sequential(nn.Flatten(),
                         nn.Linear(p2.SEQ_LENGTH * n_feat, 128), nn.ReLU(), nn.Dropout(p),
                         nn.Linear(128, 64), nn.ReLU(), nn.Dropout(p),
                         nn.Linear(64, n_cls))


def run(seed, p, segs, n_cls):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr, ytr = p8.stack(segs["train"], "pose")
    Xva, yva = p8.stack(segs["val"], "pose")
    model = build(Xtr.shape[2], n_cls, p)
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
    with torch.no_grad():
        tr = float((model(torch.from_numpy(Xtr)).argmax(1).numpy() == ytr).mean())
        vt, vp, ok = [], [], []
        for c, _, pose, hand, phone in segs["test"]:
            prob = torch.softmax(model(torch.from_numpy(p8.windows(pose))), 1).numpy()
            vt.append(c)
            vp.append(int(prob.mean(0).argmax()))
            ok += (prob.argmax(1) == c).tolist()
    vt, vp = np.array(vt), np.array(vp)
    return {"train": tr, "val": best, "test": float((vt == vp).mean()), "win": float(np.mean(ok))}, vt, vp


def main():
    labels, segs = p8.load_all()
    names = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in [0.0, P_DROPOUT]:
        res, cm = [], np.zeros((len(names), len(names)), int)
        for s in p8.SEEDS:
            r, vt, vp = run(s, p, segs, len(names))
            res.append(r)
            for t, q in zip(vt, vp):
                cm[t, q] += 1
        row = {"config": f"mlp dropout={p}", **{k: p6.fmt([r[k] for r in res]) for k in ["train", "val", "test", "win"]},
               "gap": p6.fmt([r["train"] - r["val"] for r in res]),
               **{n: f"{cm[i, i]}/{cm[i].sum()}" for i, n in enumerate(names)}, "total": f"{np.trace(cm)}/{cm.sum()}"}
        rows.append(row)
        print(f"{row['config']:<18} 학습 {row['train']:>11}  val {row['val']:>11}  차이 {row['gap']:>11}  "
              f"test {row['test']:>11}  창 {row['win']:>11}  " + "  ".join(f"{n} {row[n]}" for n in names)
              + f"  합 {row['total']}", flush=True)
    with open(OUT_DIR / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["| 설정 | 학습 창 (%) | val 창 (%) | 학습 − val (%p) | 테스트 구간 (%) | 테스트 창 (%) | " + " | ".join(names) + " | 합 |",
          "|---|---|---|---|---|---|" + "---|" * (len(names) + 1)]
    for r in rows:
        md.append(f"| {r['config']} | {r['train']} | {r['val']} | {r['gap']} | {r['test']} | {r['win']} | "
                  + " | ".join(r[n] for n in names) + f" | {r['total']} |")
    (OUT_DIR / "summary.md").write_text(
        "Pose 33점, Baseline MLP 구조. seed 0, 1, 2 평균 ± 표준편차. 클래스별·합은 테스트 구간 정답 수(3 seed 합)\n\n"
        + "\n".join(md) + "\n", encoding="utf-8")
    print(f"저장: {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
