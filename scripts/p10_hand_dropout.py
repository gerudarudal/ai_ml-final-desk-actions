# -*- coding: utf-8 -*-
# scripts/p10_hand_dropout.py
# 평가 이후 추가 실험 3: 학습 때 손 입력을 일부러 지우면, 손이 안 보이는 창에서도 버티는 모델 하나가 되는가
#
# 진단 (p9 결과): 손이 안 보이는 창에서 Pose 모델로 넘기는 규칙은 MLP에선 도움(25→27/30), CNN에선 손해(25→23/30).
#   손이 없는 창(손 입력 = 0)을 학습 때 거의 못 봐서, 그 창에서 모델마다 아무렇게나 답하는 것이 원인으로 보임.
# 바꾼 것 (하나): Pose+손+폰 모델을 학습할 때 창마다 확률 P_DROP으로 손 입력을 0으로 지움
#   (손 관절 126 + 손 검출 여부 2 + 손에 딸린 휴대폰~손목 거리 2 → 실제로 손이 안 잡힌 창과 같은 모양)
#   P_DROP = 0.3, 테스트를 보기 전에 정함. 매 batch마다 새로 뽑음. 검증·테스트 입력은 건드리지 않음
# 나머지는 p8과 모두 같음: 같은 데이터·고정 val·p3 학습 설정·seed 0·1·2 → p_drop=0 행이 p8 Pose+손+폰과 같은 숫자
#
# 출력: results/experiments/hand_dropout/summary.md, summary.csv
# 사용: python scripts/p10_hand_dropout.py [--models mlp cnn1d]
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import p3_train_mlp as p3  # noqa: E402
import p6_experiments as p6  # noqa: E402
import p8_experiments as p8  # noqa: E402
import p9_hand_fallback as p9  # noqa: E402

OUT_DIR = ROOT / "results" / "experiments" / "hand_dropout"
INP = "pose+hands+phone"
P_DROP = 0.3
HAND = slice(99, 99 + 128)            # 손 관절 126 + 손 검출 여부 2
HAND_DIST = slice(99 + 128 + 5, None)  # 휴대폰 [점수, cx, cy, w, h] 뒤의 손목 거리 2


def run(model_name, seed, p_drop, segs, n_cls):
    """p8.run과 같은 학습 + 손 지우기 (p_drop=0이면 p8.run과 같은 난수 순서)"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr, ytr = p8.stack(segs["train"], INP)
    Xva, yva = p8.stack(segs["val"], INP)
    model = p6.build(model_name, Xtr.shape[2], n_cls)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                        batch_size=p3.BATCH_SIZE, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=p3.LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(1000 + seed)  # 지우기 난수는 따로 → 학습 순서 난수는 p8과 같음
    best, best_state = -1.0, None
    for _ in range(p3.EPOCHS):
        model.train()
        for X, y in loader:
            if p_drop > 0:
                keep = (torch.rand(X.shape[0], 1, 1, generator=gen) >= p_drop).float()
                X = X.clone()
                X[:, :, HAND] *= keep
                X[:, :, HAND_DIST] *= keep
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
    return best, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["mlp", "cnn1d"])
    args = ap.parse_args()
    labels, segs = p8.load_all()
    names = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 참고: 학습 창 중 실제로 손이 적게 잡힌(검출률 < 0.5) 창 비율
    tr_rates = np.concatenate([p8.windows(h[:, 126:128].max(1)[:, None])[:, :, 0].mean(1)
                               for _, _, _, h, _ in segs["train"] if p8.windows(h[:, :1]) is not None])
    print(f"학습 창 중 손 검출률 < 0.5: {(tr_rates < 0.5).mean() * 100:.1f}%  (P_DROP = {P_DROP})")
    rows = []
    for m in args.models:
        for p_drop in [0.0, P_DROP]:
            a = {k: [] for k in ["val", "val_seg", "test", "win", "low", "high"]}
            cm = np.zeros((len(names), len(names)), int)
            low_ok = low_n = 0
            for s in p8.SEEDS:
                val_win, model = run(m, s, p_drop, segs, len(names))
                w = {sp: p9.seg_windows(segs[sp], INP, model) for sp in ["val", "test"]}
                for sp in ["val", "test"]:
                    vt = np.array([c for c, _, _, _ in w[sp]])
                    vp = np.array([int(pr.mean(0).argmax()) for _, _, pr, _ in w[sp]])
                    if sp == "val":
                        a["val_seg"].append(float((vt == vp).mean()))
                    else:
                        a["test"].append(float((vt == vp).mean()))
                        for t, q in zip(vt, vp):
                            cm[t, q] += 1
                wt = np.concatenate([[c] * len(pr) for c, _, pr, _ in w["test"]])
                wp = np.concatenate([pr.argmax(1) for _, _, pr, _ in w["test"]])
                rate = np.concatenate([r for _, _, _, r in w["test"]])
                ok = wt == wp
                a["val"].append(val_win)
                a["win"].append(float(ok.mean()))
                a["low"].append(float(ok[rate < 0.5].mean()))
                a["high"].append(float(ok[rate >= 0.5].mean()))
                low_ok += int(ok[rate < 0.5].sum())
                low_n += int((rate < 0.5).sum())
            row = {"config": f"{m} p_drop={p_drop}", **{k: p6.fmt(v) for k, v in a.items()},
                   "low_correct": f"{low_ok}/{low_n}",
                   **{n: f"{cm[i, i]}/{cm[i].sum()}" for i, n in enumerate(names)}, "total": f"{np.trace(cm)}/{cm.sum()}"}
            rows.append(row)
            print(f"{row['config']:<20} val창 {row['val']:>11}  val구간 {row['val_seg']:>11}  test {row['test']:>11}  "
                  f"창 {row['win']:>11}  손없는창 {row['low']:>11} ({row['low_correct']})  손있는창 {row['high']:>11}  "
                  + "  ".join(f"{n} {row[n]}" for n in names) + f"  합 {row['total']}", flush=True)
    with open(OUT_DIR / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    md = ["| 설정 | val 창 (%) | val 구간 (%) | 테스트 구간 (%) | 테스트 창 (%) | 손 없는 창 (%) | 손 있는 창 (%) | "
          + " | ".join(names) + " | 합 |", "|---|---|---|---|---|---|---|" + "---|" * (len(names) + 1)]
    for r in rows:
        md.append(f"| {r['config']} | {r['val']} | {r['val_seg']} | {r['test']} | {r['win']} | {r['low']} | {r['high']} | "
                  + " | ".join(r[n] for n in names) + f" | {r['total']} |")
    (OUT_DIR / "summary.md").write_text(
        f"Pose+손+폰 입력, 학습 때 창마다 확률 p_drop으로 손 입력을 0으로 지움. seed 0, 1, 2 평균 ± 표준편차. "
        f"'손 없는 창' = 테스트 창 중 손 검출률 < 0.5. 클래스별은 테스트 구간 정답 수(3 seed 합)\n\n"
        + "\n".join(md) + "\n", encoding="utf-8")
    print(f"저장: {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
