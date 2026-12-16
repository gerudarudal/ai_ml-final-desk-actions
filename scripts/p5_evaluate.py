# scripts/p5_evaluate.py
# p3로 학습한 Baseline MLP를 테스트 영상 전체로 평가 → 정확도와 혼동행렬을 results/ 에 저장 (Week 14: Confusion Matrix)
#
# 입력: checkpoints/best_mlp.pth (p3), data/dataset/labels.json (p2),
#       data/test_keypoints/<Class>/*.npz  ← 폴더 이름 = 정답 클래스
# 예측: p4와 같은 방식. 영상을 30프레임 창으로 자르고 모든 창의 softmax 확률을 평균 → 영상 1개당 예측 1개
# 출력 (results/):
#   confusion_matrix.png          영상 단위 혼동행렬 (행 = 정답, 열 = 예측)
#   confusion_matrix_windows.png  창(1초) 단위 혼동행렬
#   classification_report.txt     정확도 + 클래스별 precision / recall / F1
#   test_predictions.csv          영상별 정답·예측·확률 → 틀린 영상을 다시 보고 원인 분석
#
# 사용: python scripts/p5_evaluate.py
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p4_predict import ActionMLP, create_sequences, load_raw_keypoints  # noqa: E402  (p4와 같은 전처리)

MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
TEST_DIR = ROOT / "data" / "test_keypoints"
RESULT_DIR = ROOT / "results"


def test_files():
    """data/test_keypoints/<Class>/*.npz|npy → [(경로, 클래스)]"""
    return [(p, p.parent.name) for p in sorted(TEST_DIR.glob("*/*")) if p.suffix.lower() in {".npz", ".npy"}]


def save_confusion_matrix(y_true, y_pred, names, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(names)))  # 행 = 정답, 열 = 예측
    fig, ax = plt.subplots(figsize=(1.3 * len(names) + 2.5, 1.3 * len(names) + 2))
    ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    acc = accuracy_score(y_true, y_pred) if len(y_true) else 0.0
    ax.set_title(f"{title}\naccuracy = {acc * 100:.1f}%  (n = {len(y_true)})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return cm, acc


def report_text(vid_true, vid_pred, win_true, win_pred, names, n_ok, n_vid):
    kw = dict(labels=range(len(names)), target_names=names, digits=3, zero_division=0)
    cm = confusion_matrix(vid_true, vid_pred, labels=range(len(names)))
    return (f"Video-level accuracy : {accuracy_score(vid_true, vid_pred) * 100:.1f}%  ({n_ok}/{n_vid} videos)\n"
            f"Window-level accuracy: {accuracy_score(win_true, win_pred) * 100:.1f}%  ({len(win_true)} windows)\n\n"
            f"== Video-level (rows = true, cols = predicted) ==\n{names}\n{cm}\n\n"
            + classification_report(vid_true, vid_pred, **kw)
            + "\n== Window-level ==\n" + classification_report(win_true, win_pred, **kw))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)  # {"Phone": 0, ...}
    names = [name for name, _ in sorted(labels.items(), key=lambda kv: kv[1])]

    model = ActionMLP(num_classes=len(labels)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    files = test_files()
    if not files:
        sys.exit(f"테스트 키포인트가 없습니다: {TEST_DIR}/<Class>/*.npz")

    rows = []
    vid_true, vid_pred, win_true, win_pred = [], [], [], []
    for path, cls in files:
        if cls not in labels:
            print(f"[skip] 학습에 없는 클래스 폴더: {cls}/{path.name}")
            continue
        motion = load_raw_keypoints(path)
        try:
            X = torch.from_numpy(create_sequences(motion)).to(device)
        except ValueError:
            print(f"[skip] 30프레임보다 짧음: {cls}/{path.name} ({len(motion)}프레임)")
            continue
        with torch.no_grad():
            prob = torch.softmax(model(X), dim=1).cpu().numpy()  # (창 수, 클래스 수)
        avg = prob.mean(axis=0)
        true_id, pred_id = labels[cls], int(avg.argmax())
        vid_true.append(true_id)
        vid_pred.append(pred_id)
        win_true += [true_id] * len(prob)
        win_pred += prob.argmax(axis=1).tolist()
        rows.append({"file": f"{cls}/{path.name}", "true": cls, "pred": names[pred_id],
                     "correct": int(true_id == pred_id), "confidence": round(float(avg[pred_id]), 4),
                     "windows": len(prob), "window_acc": round(float((prob.argmax(1) == true_id).mean()), 4),
                     **{f"p_{n}": round(float(avg[i]), 4) for i, n in enumerate(names)}})
    if not rows:
        sys.exit("평가할 수 있는 테스트 영상이 없습니다.")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix(vid_true, vid_pred, names, "Baseline MLP - test videos", RESULT_DIR / "confusion_matrix.png")
    save_confusion_matrix(win_true, win_pred, names, "Baseline MLP - test windows (1 s)",
                          RESULT_DIR / "confusion_matrix_windows.png")
    with open(RESULT_DIR / "test_predictions.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    text = report_text(vid_true, vid_pred, win_true, win_pred, names, sum(r["correct"] for r in rows), len(rows))
    (RESULT_DIR / "classification_report.txt").write_text(text, encoding="utf-8")

    print(text)
    wrong = [r for r in rows if not r["correct"]]
    if wrong:
        print("틀린 영상 (다시 보고 원인 확인):")
        for r in wrong:
            print(f"  {r['file']}: 정답 {r['true']} → 예측 {r['pred']} ({r['confidence'] * 100:.0f}%)")
    print(f"\n저장: {RESULT_DIR.relative_to(ROOT)}/confusion_matrix.png, confusion_matrix_windows.png, "
          "classification_report.txt, test_predictions.csv")


if __name__ == "__main__":
    main()
