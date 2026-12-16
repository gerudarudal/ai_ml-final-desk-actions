# scripts/p6_make_variant.py
# 데이터 변형 A/B 비교용 학습 폴더 만들기
#
# A (기본) = data/raw_keypoints/            : 검출이 잘 되는 구간만 잘라 넣은 데이터
# B (변형) = data/variants/<이름>/          : A를 복사한 뒤 일부 파일을 다른 버전으로 바꿈
#   같은 프레임이 A용·B용 파일에 겹치므로 두 버전을 한 학습 폴더에 같이 넣지 않음
#   (같은 장면 중복 + train/val에 나뉘면 val 점수 부풀림)
#
# 변형 정의 (VARIANTS):
#   stretch_full : 측면 자리 스트레칭 영상(my2_stretch.mp4)을
#                  잘라 쓴 두 구간(0:00–0:22, 0:33–0:46, 약 35초) 대신 전체 0:00–0:57로 교체
#                  → 질문: "검출 잘 되는 프레임만" vs "잘린 관절·검출 끊김 포함, 더 많은 양"
#
# 사용: python scripts/p6_make_variant.py stretch_full [--extract]
#         --extract : 교체할 파일(전체 구간 키포인트)을 아직 안 뽑았으면 추출 (CPU로 몇 분)
#       python scripts/p6_experiments.py --raw-dir data/variants/stretch_full --tag stretch_full
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

RAW_DIR = ROOT / "data" / "raw_keypoints"
ALT_DIR = ROOT / "data" / "alt_keypoints"   # 교체용 파일 (A 학습에는 안 들어감)
VAR_DIR = ROOT / "data" / "variants"
VIDEO_DIR = ROOT / "data" / "raw_videos" / "youtube"

VARIANTS = {
    "stretch_full": {
        "remove": ["Stretching/yt_my2_stretch_0.npz", "Stretching/yt_my2_stretch_33.npz"],
        "add": [{"file": "Stretching/yt_my2_stretch_full.npz", "video": "my2_stretch.mp4", "start": 0, "end": None}],
    },
}


def extract_alt(item):
    """교체용 구간을 p1과 같은 방식(30fps, 새 트래커)으로 추출해 data/alt_keypoints/ 에 저장"""
    from p1_extract_local import extract
    from p1_youtube import quality
    out = ALT_DIR / item["file"]
    rows, fps, n, det = extract(VIDEO_DIR / item["video"], item["start"], item["end"])
    d, v = quality(rows, n, det)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, data=rows, fps=fps)
    print(f"추출: {out.relative_to(ROOT)}  {n / 30:.0f}초, 검출 {d:.0%}, 팔 visibility {v:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=sorted(VARIANTS))
    ap.add_argument("--extract", action="store_true", help="교체용 키포인트가 없으면 추출")
    args = ap.parse_args()
    spec = VARIANTS[args.name]

    for item in spec["add"]:
        if not (ALT_DIR / item["file"]).exists():
            if not args.extract:
                sys.exit(f"{ALT_DIR / item['file']} 가 없습니다. --extract 를 붙여 실행하세요.")
            extract_alt(item)

    dst = VAR_DIR / args.name
    if dst.exists():
        shutil.rmtree(dst)  # 매번 A에서 새로 만들어 A의 최신 상태를 따라감
    shutil.copytree(RAW_DIR, dst)
    for rel in spec["remove"]:
        f = dst / rel
        print(("삭제: " if f.exists() else "[없음] ") + rel)
        f.unlink(missing_ok=True)
    for item in spec["add"]:
        (dst / item["file"]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ALT_DIR / item["file"], dst / item["file"])
        print("추가: " + item["file"])
    print(f"\n완료: {dst.relative_to(ROOT)}\n"
          f"실행: python scripts/p6_experiments.py --raw-dir data/variants/{args.name} --tag {args.name}")


if __name__ == "__main__":
    main()
