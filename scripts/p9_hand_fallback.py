# -*- coding: utf-8 -*-
# scripts/p9_hand_fallback.py
# 평가 이후 추가 실험 2: 손이 안 보이는 창에서는 Pose 모델로 넘기면 손 입력의 부작용이 줄어드는가
#
# 진단 (p8 결과): Pose+손+폰 모델은 휴대폰 0/6 → 5/6으로 좋아졌지만,
#   손이 거의 안 잡힌 구간(타이핑 1:38, 손 검출 3%)은 Pose만 쓸 때 맞히던 것을 틀림.
#   손이 없으면 손 128차원이 전부 0 → 학습 때 거의 못 본 입력이라 모델이 엉뚱하게 답함.
# 바꾼 것 (하나): 창(30프레임)마다 손 검출률 r = (한 손이라도 잡힌 프레임 비율)을 보고
#   r ≥ τ 이면 Pose+손+폰 모델의 확률, r < τ 이면 Pose 모델의 확률을 쓴다. 구간 예측 = 창 확률 평균 (p4와 같음)
#   τ는 테스트를 보지 않고 정함: 미리 정한 0.5 + val 구간 정확도로 고른 값(동점이면 0.5에 가까운 값)
# 나머지는 p8과 모두 같음: 같은 학습(p8.run), 같은 seed 0·1·2 → pose / pose+hands+phone 행이 p8과 같은 숫자
#
# 출력: results/experiments/hand_fallback/summary.md, summary.csv, low_hand_windows.csv, cm_<설정>.png
# 사용: python scripts/p9_hand_fallback.py [--models mlp cnn1d]
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import p6_experiments as p6  # noqa: E402
import p8_experiments as p8  # noqa: E402

OUT_DIR = ROOT / "results" / "experiments" / "hand_fallback"
HANDS_INPUT = "pose+hands+phone"
TAU_FIXED = 0.5
TAU_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def seg_windows(segs, inp, model):
    """구간마다 (라벨, 이름, 창별 확률 (N,K), 창별 손 검출률 (N,))"""
    out = []
    with torch.no_grad():
        for c, name, pose, hand, phone in segs:
            w = p8.windows(p8.make(pose, hand, phone, inp))
            if w is None:
                continue
            prob = torch.softmax(model(torch.from_numpy(w)), 1).numpy()
            seen = hand[:, 126:128].max(1)                          # 프레임마다 한 손이라도 잡혔나
            rate = p8.windows(seen[:, None])[:, :, 0].mean(1)       # 같은 창 → 창별 검출률
            out.append((c, name, prob, rate))
    return out


def combine(pose_w, hand_w, tau):
    """창마다 손 검출률로 모델 선택 → 구간 정답/예측, 창 정답/예측, Pose로 넘긴 창 비율"""
    vt, vp, wt, wp, n_fb, n = [], [], [], [], 0, 0
    for (c, _, pp, _), (_, _, hp, rate) in zip(pose_w, hand_w):
        use_pose = rate < tau
        prob = np.where(use_pose[:, None], pp, hp)
        vt.append(c)
        vp.append(int(prob.mean(0).argmax()))
        wt += [c] * len(prob)
        wp += prob.argmax(1).tolist()
        n_fb += int(use_pose.sum())
        n += len(prob)
    vt, vp = np.array(vt), np.array(vp)
    return float((vt == vp).mean()), float((np.array(wt) == np.array(wp)).mean()), n_fb / n, vt, vp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["mlp", "cnn1d"])
    args = ap.parse_args()
    labels, segs = p8.load_all()
    names = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary, low_rows = [], []
    for m in args.models:
        acc = {k: {"val": [], "test": [], "win": [], "fb": [], "T": [], "P": []}
               for k in ["pose", "hands", "fb0.5", "fb-val"]}
        taus = []
        for s in p8.SEEDS:
            _, _, _, pose_model = p8.run(m, "pose", s, labels, segs)
            _, _, _, hand_model = p8.run(m, HANDS_INPUT, s, labels, segs)
            pw = {sp: seg_windows(segs[sp], "pose", pose_model) for sp in ["val", "test"]}
            hw = {sp: seg_windows(segs[sp], HANDS_INPUT, hand_model) for sp in ["val", "test"]}
            # τ를 val 구간 정확도로 고름 (동점이면 창 정확도, 그다음 0.5에 가까운 값)
            score = {t: combine(pw["val"], hw["val"], t)[:2] for t in TAU_GRID}
            tau_val = max(TAU_GRID, key=lambda t: (score[t][0], score[t][1], -abs(t - TAU_FIXED)))
            taus.append(tau_val)
            for key, tau in [("pose", 1.01), ("hands", -1.0), ("fb0.5", TAU_FIXED), ("fb-val", tau_val)]:
                va = combine(pw["val"], hw["val"], tau)[0]
                te, win, fb, vt, vp = combine(pw["test"], hw["test"], tau)
                for k, v in [("val", va), ("test", te), ("win", win), ("fb", fb)]:
                    acc[key][k].append(v)
                acc[key]["T"] += vt.tolist()
                acc[key]["P"] += vp.tolist()
            # 진단 확인: 손이 적은 창(r < 0.5)에서 두 모델의 창 정확도
            for sp in ["val", "test"]:
                for (c, nm, pp, _), (_, _, hp, rate) in zip(pw[sp], hw[sp]):
                    low = rate < TAU_FIXED
                    if low.any():
                        low_rows.append({"model": m, "seed": s, "split": sp, "segment": nm, "class": names[c],
                                         "low_windows": int(low.sum()), "windows": len(rate),
                                         "pose_correct": int((pp[low].argmax(1) == c).sum()),
                                         "hands_correct": int((hp[low].argmax(1) == c).sum())})
        for key, label in [("pose", "Pose만"), ("hands", "Pose+손+폰"),
                           ("fb0.5", f"넘기기 τ={TAU_FIXED}"), ("fb-val", f"넘기기 τ=val 선택 {taus}")]:
            a = acc[key]
            cm = confusion_matrix(a["T"], a["P"], labels=range(len(names)))
            row = {"config": f"{m} {label}", **{k: p6.fmt(a[k]) for k in ["val", "test", "win"]},
                   "fallback_windows": p6.fmt(a["fb"]),
                   **{n: f"{cm[i, i]}/{cm[i].sum()}" for i, n in enumerate(names)}, "total": f"{np.trace(cm)}/{cm.sum()}"}
            summary.append(row)
            print(f"{row['config']:<36} val {row['val']:>12}  test {row['test']:>12}  창 {row['win']:>12}  "
                  f"Pose로 {row['fallback_windows']:>10}  " + "  ".join(f"{n} {row[n]}" for n in names), flush=True)
            if key.startswith("fb"):
                fig, ax = plt.subplots(figsize=(6.5, 6))
                ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, cmap="Blues", colorbar=False)
                ax.set_title(f"{m} fallback {key[3:]} - test (3 seeds summed)")
                plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
                fig.tight_layout()
                fig.savefig(OUT_DIR / f"cm_{m}_{key.replace('.', '')}.png", dpi=150)
                plt.close(fig)
    for fname, rows in [("summary.csv", summary), ("low_hand_windows.csv", low_rows)]:
        with open(OUT_DIR / fname, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    md = ["| 설정 | val (%) | 테스트 구간 (%) | 테스트 창 (%) | Pose로 넘긴 창 | " + " | ".join(names) + " |",
          "|---|---|---|---|---|" + "---|" * len(names)]
    for r in summary:
        md.append(f"| {r['config']} | {r['val']} | {r['test']} | {r['win']} | {r['fallback_windows']} | "
                  + " | ".join(r[n] for n in names) + " |")
    (OUT_DIR / "summary.md").write_text(
        "seed 0, 1, 2 평균 ± 표준편차. 클래스별은 테스트 구간 정답 수(3 seed 합). "
        "'Pose로 넘긴 창' = 테스트 창 중 손 검출률 < τ라 Pose 모델을 쓴 비율\n\n" + "\n".join(md) + "\n", encoding="utf-8")
    print(f"저장: {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
