# AI & Machine Learning Assignments

2026-2 AI & Machine Learning · 20223851 전현후

| 작업 | 내용 | 상태 |
|---|---|---|
| [0. MNIST Classification](#0-mnist-classification) | Baseline MLP를 개선한 MLP로 손글씨 숫자 분류 | 완료 (과제 2) |
| [1. 3D Motion Data Post-Processing](#1-3d-motion-data-post-processing) | 춤 영상 3개의 키포인트 문제를 찾아 11단계 후처리로 해결 | 완료 (과제 3) |
| [2. Desk Study Action Recognition](#2-desk-study-action-recognition) | 책상 앞 행동 5가지를 키포인트로 분류, 모델·입력·데이터 비교 실험 | 완료 (기말 프로젝트) |

## 설치

```bash
# Python 3.9
pip install -r requirements.txt
```

원본 영상은 개인정보·저작권 때문에 저장소에 없습니다. 대신 **영상에서 추출한 키포인트**가 들어 있어 키포인트 다음 단계부터 다시 실행할 수 있습니다.

---

## 0. MNIST Classification

수업의 Baseline MLP(784 → 512 Tanh → 10)가 과적합(검증 loss가 학습 loss의 6.3배)인 것을 확인하고, ReLU·은닉층 추가·BatchNorm·Dropout을 넣은 MLP를 같은 조건(Adam, lr 1e-3, batch 64, 10 epoch, seed 0)으로 학습해 비교했습니다.

```
Baseline: 784 → Linear 512 → Tanh → Linear 10 → Softmax
내 MLP : 784 → [Linear 512 → BN → ReLU → Dropout 0.2] → [Linear 256 → BN → ReLU → Dropout 0.2] → Linear 10 → Softmax
```

| 모델 | 파라미터 | 학습 loss | 검증 loss | 정확도 | 오답 |
|---|---|---|---|---|---|
| Baseline MLP | 407,050 | 0.0112 | 0.0702 | 98.00% | 200 |
| 내 MLP | 537,354 | 0.0318 | 0.0506 | 98.36% | 164 |

- 과적합 감소: 검증/학습 loss 비율 6.3× → 1.6×
- 1 epoch 정확도 94.4% → 97.2% (ReLU + BatchNorm)
- 직접 쓴 손글씨 7·8·9: 3/3 정답 (`my_digits/`)
- 한계: 이미지를 784개 값으로 펴서 픽셀 위치 관계를 잃음 → 99개는 두 모델 모두 틀림. 다음 단계는 CNN

![학습 곡선](output/mnist_results/loss_acc_curves.png)

```bash
python scripts/my_mnist.py                     # 두 모델 학습 + 비교 → output/mnist_results/ (MNIST는 ./data에 자동 다운로드)
python scripts/compare_models.py my_digits     # 학습된 두 모델 비교 (오답 수, 숫자별 오답, 손글씨)
python scripts/predict_my_digits.py my_digits  # 내 손글씨 분류
python scripts/ex2_mnist.py                    # (참고) 수업 원본 Baseline 코드
```

원본 코드에서 고친 점: 검증 때 `model.eval()` 후 다음 epoch에 `model.train()`으로 돌아가지 않던 문제 (Dropout·BN이 있는 모델에서 학습이 달라짐)

---

## 1. 3D Motion Data Post-Processing

같은 안무를 서로 다른 3명이 춘 YouTube Shorts 영상에서 3D 관절을 추출하고, 데이터에서 찾은 문제마다 처리 단계를 하나씩 대응한 11단계 후처리(P1~P11)를 만들어 수업에서 제공된 방법과 수치로 비교했습니다.

### 결과 (3개 영상 평균, 30fps 기준)

| 지표 | 원본 | 제공 방법 | 최종 (P1~P11) |
|---|---|---|---|
| 바닥 아래 관절 | 26.6% | 0% | 0% |
| 발 모양 왜곡 (clamp) | – | 11.5% | 0% |
| 좌우 뒤바뀜 (회/영상) | 8.3 | 8.3 | 0 |
| 튀는 프레임 (개/영상) | 39.0 | 38.3 | 0.7 |
| 떨림 (mm/frame²) | 49.2 | 52.2 (+6%) | 14.7 (−70%) |
| 뼈 길이 변동 (CV) | 11.7% | 11.7% | 0% |

![단계별 지표](results/processing/fig4_stage_metrics.png)

### 처리 단계 (`scripts/p1_3_pipeline.py`)

| 단계 | 해결하는 문제 | 방법 |
|---|---|---|
| P1 빠진 프레임 | 미검출 프레임 | 시간축 복원 후 선형 보간 |
| P2 fps 통일 | 영상마다 fps 다름 (30/60) | 30fps로 리샘플 |
| P3 좌우 교정 | 좌우 관절 라벨 뒤바뀜 | 90° 넘는 급반전 구간 중 영상 평균과 반대인 구간만 교체, 얼굴은 같은 프레임 어깨 기준 |
| P4 신뢰도 보간 | 가려진 관절 | visibility < 0.5 구간(0.5초 이하) 보간 |
| P5 튀는 값 | 순간이동 관절 | Hampel 필터 (7프레임, 3σ) |
| P6 smoothing | 떨림 | Savitzky-Golay (9프레임, 2차), 필터 4종 비교 후 선택 |
| P7 뼈 길이 | 뼈 길이 변동 | 중앙값 길이로 고정 |
| P8 바닥 기준 | clamp로 발 모양 왜곡 | 뒤꿈치·발끝 4점 최저점 |
| P9 바닥 안정화 | 바닥 보정이 떨림을 전파 | min(SG(g), g) |
| P10 방향 | 영상마다 몸 방향 다름 | 영상 평균 방향을 카메라 정면으로 1회 회전 |
| P11 크기 | 체격 차이 | 척추+다리 = 1.25m 균일 배율 |

### 실행

```bash
# (영상이 필요할 때만) YouTube 다운로드 + 키포인트 추출 → data/raw_videos/, data/raw_keypoints/*.npz
python scripts/p1_create_raw_keypoints.py

python scripts/p1_2_post_processing.py   # 수업에서 제공된 후처리 (비교 기준)
python scripts/p1_3_pipeline.py          # 11단계 후처리 → data/processed/ (단계별 npy, Unity CSV)
python scripts/p1_4_evaluate.py          # 지표 계산 + 그림 → results/processing/
python scripts/p1_5_make_video.py        # Unity 렌더 프레임 + 원본 영상 → 비교 영상 (영상 필요)
```

- `data/raw_keypoints/dance*.npz`: 사용한 영상 3개의 키포인트 (포함)
- `p1_3_pipeline.py`는 원본 영상에서 fps를 읽습니다. 영상이 없으면 30fps로 가정하므로, `dance3_cathcovs`(60fps)까지 같은 결과를 얻으려면 먼저 `p1_create_raw_keypoints.py`로 영상을 받으세요.
- Unity 비교 재생 스크립트(MotionCompareViewer 등)와 보고서는 Processing 과제 저장소에 있습니다: https://github.com/gerudarudal/3D-Motion-Data-Post-Processing-_-AI-machine-learning

### 한계
- 0.5초 넘게 가려진 관절은 보간하지 않고 원래 값 유지
- MediaPipe 3D 좌표는 골반 중심이라 점프·이동 궤적이 없음
- dance2에서 실제로 뒤돈 약 9프레임도 P3가 오검출로 보고 뒤집음 (MediaPipe가 얼굴까지 거울처럼 뒤집어 데이터만으로 구분 불가)

---

## 2. Desk Study Action Recognition

책상 앞에서 하는 행동 5가지를 **MediaPipe 신체 키포인트만으로** 분류합니다.
스터디 타이머 앱은 타이머가 켜진 시간만 기록할 뿐 실제로 공부했는지는 모릅니다. 포즈로 행동을 분류하면 화면을 녹화하지 않고도 집중 시간과 딴짓 시간을 기록할 수 있습니다.

### 라벨 정의

| 클래스 | 라벨 규칙 |
|---|---|
| Phone (휴대폰) | 휴대폰을 얼굴 높이로 들거나 책상에 두고 보며 화면을 만짐 |
| Sleeping (졸기) | 고개를 옆으로 돌려 책상에 엎드리거나, 의자에 뒤로 기대 눈을 감음 |
| Stretching (기지개) | 앉은 채로 두 팔을 머리 위·옆으로 뻗음 |
| Typing (타이핑) | 두 손이 키보드 위에서 번갈아 움직임 |
| Writing (필기) | 펜을 쥐고 종이 위에서 손이 움직임 |

- 촬영할 때 행동 사이에 3초씩 멈추고, `data/youtube_list.csv`에 행동별 시작·끝 시각을 적어 **전환 동작은 잘라냄**
- 라벨 번호는 폴더 이름의 알파벳 순서 (`data/dataset/labels.json`: Phone 0 … Writing 4)
- 얼굴을 팔에 묻고 엎드린 자세는 검출률이 0~67%라 제외하고, 고개를 옆으로 돌린 자세로 다시 촬영 (아래 "품질 기준")

### 데이터

| 구분 | 출처 | 구간 수 | 쓰임 |
|---|---|---|---|
| 학습 | 직접 촬영 측면·정면 영상 + YouTube 공부 영상 4개 | 24 | 학습 |
| 검증 (val) | 직접 촬영 **45° 영상 전체** (`data/val_split.json`으로 고정) | 5 (클래스당 1) | epoch 선택 |
| 테스트 | **다른 장소·옷·카메라 높이**에서 따로 촬영한 정면 영상 | 10 (클래스당 2) | 최종 평가 |
| 어려운 조건 테스트 | 근접·저각도 옛 영상 (Phone, Sleeping) | 2 | 참고용 |

- 클래스별 구간 수 (학습+val): Phone 3, Sleeping 6, Stretching 5, Typing 6, Writing 9 → 1초 창 기준 train 3126 / val 747
- 키포인트: MediaPipe BlazePose world landmarks (`model_complexity=2`), 30fps, `npz["data"]` = `[frame, landmark, x, y, z, visibility]`
- **품질 기준** (`data/youtube_quality.csv`): 검출률 ≥ 90%, 팔 관절 visibility ≥ 0.5, 10초 이상. 미달 구간은 `data/excluded_keypoints/`로 뺌
- 원본 영상은 개인정보·저작권 때문에 올리지 않았고, **키포인트부터 다시 실행**할 수 있습니다.
- 한계: 학습·테스트 모두 **같은 사람**(본인)이 등장합니다. 장소·옷·카메라는 다르지만 사람은 독립이 아닙니다.

### 실행 (키포인트가 들어 있으므로 2)부터 바로 실행 가능)

```bash
# 1) (영상이 있을 때만) 영상 구간 → 키포인트 + 품질 검사
#    data/youtube_list.csv 의 각 줄(클래스, 영상, 시작, 끝, split)을 읽어 추출
#    → data/raw_keypoints | test_keypoints | hard_test_keypoints/<Class>/*.npz
python scripts/p1_youtube.py

# 2) 키포인트 → 학습 데이터 (30프레임 창, 15프레임 간격, val은 data/val_split.json의 영상)
python scripts/p2_create_dataset.py

# 3) Baseline MLP 학습 → checkpoints/best_mlp.pth
python scripts/p3_train_mlp.py

# 4) 테스트 영상 전체 평가 → results/confusion_matrix.png, classification_report.txt, test_predictions.csv
python scripts/p5_evaluate.py

# 5) 테스트 영상 1개 예측 (모든 창의 확률 평균) + Viser 3D 재생
python scripts/p4_predict.py data/test_keypoints/Writing/yt_test1_front_0.npz

# 6) 비교 실험 (모델 3종 × 관절 2종 × 클래스 가중치 × 회전 정규화, seed 3개) → results/experiments/final_A/
python scripts/p6_experiments.py --class-weight --norm --tag final_A
#    스트레칭 데이터 변형(잘라 쓴 구간 A vs 전체 B) 비교 → results/experiments/final_B/
python scripts/p6_make_variant.py stretch_full
python scripts/p6_experiments.py --norm --raw-dir data/variants/stretch_full --tag final_B

# 7) (테스트 원본 영상이 있을 때만) 데모 영상: 1초 창 예측 라벨을 영상 위에 표시 → results/demo/
python scripts/p7_demo_video.py test1_front.mp4

# 8) (평가 이후) 손가락 관절·휴대폰 위치 추가 실험
#    추출은 원본 영상이 있을 때만 필요 (결과 npz가 data/hand_keypoints/에 들어 있음)
python scripts/p8_extract_hands_phone.py --split train   # + --split test
python scripts/p8_experiments.py                          # → results/experiments/hands_phone/
python scripts/p8_experiments.py --save-model             # MLP Pose+손+폰, seed 0 → checkpoints/mlp_hands_phone.pth
python scripts/p7_demo_video.py test1_front.mp4 --hands   # 손·폰 모델 데모 영상 (원본 영상이 있을 때만)
python scripts/p9_hand_fallback.py                       # 손이 안 보이는 창은 Pose 모델로 → results/experiments/hand_fallback/
python scripts/p10_hand_dropout.py                       # 학습 때 손 입력 30% 지우기 → results/experiments/hand_dropout/
```

CPU에서 2)~4)는 몇 분, 6)은 설정 24개 × seed 3개라 1시간 정도 걸립니다.

### 결과

**Baseline MLP** (p2 → p3 → p5, seed 42): val 56.0%, 테스트 영상 6/10 (60%), 창 단위 55.4%

![Baseline 혼동행렬](results/confusion_matrix.png)

**비교 실험** (seed 0·1·2 평균 ± 표준편차, 전체 표: `results/experiments/final_A/summary.md`)

| 설정 | 파라미터 | val (%) | 테스트 영상 (%) |
|---|---|---|---|
| MLP 전신 (Baseline과 같은 구조) | 388,869 | 56.0 ± 0.1 | 66.7 ± 4.7 |
| MLP 상반신 (관절 0~22) | 273,669 | 57.9 ± 1.9 | 66.7 ± 9.4 |
| 1D-CNN 전신 | 52,869 | 56.0 ± 1.4 | 63.3 ± 4.7 |
| 1D-CNN 상반신 | 43,269 | 60.2 ± 1.7 | 60.0 ± 8.2 |
| 1D-CNN 상반신 + 클래스 가중치 | 43,269 | **61.7 ± 0.4** | 66.7 ± 4.7 |
| MLP 전신 + 클래스 가중치 | 388,869 | 55.8 ± 0.2 | 63.3 ± 9.4 |
| MLP 전신 + 회전 정규화 | 388,869 | 57.8 ± 1.6 | 66.7 ± 4.7 |
| 1D-CNN 전신 + 회전 정규화 | 52,869 | 58.5 ± 2.4 | 66.7 ± 4.7 |

테스트 영상은 10개라 1개 = 10%p입니다. 표준편차 안의 차이는 "차이 없음"으로 봅니다.

### 실험의 흐름 (진단 → 바꾼 것 → 결과 → 해석)

보고서 10쪽의 실험 표와 같습니다. 각 행의 "다음"이 다음 행의 진단이 되고, 한 번에 하나만 바꿨습니다(위 결과 표의 조합 줄은 효과가 더해지는지 보는 참고). 7~9는 12/17 평가 이후에 추가했습니다(아래 "평가 이후 변경 사항").

| # | 진단 (앞 결과에서 찾은 문제) | 바꾼 것 (하나) | 결과 | 해석 → 다음 |
|---|---|---|---|---|
| 1 | 얼굴을 묻고 엎드리면 검출 1~15% → 빈 프레임이 이어 붙어 가짜 움직임 | 품질 기준 + 고개를 옆으로 돌려 재촬영 | 재촬영 구간 검출 99~100%, 테스트 Sleeping 5/6 (seed 3개 합) | 데이터 품질부터 확보 → 이제 모델을 비교할 수 있음 |
| 2 | 무작위 분할에서 Stretching 파일 1개만 바꿔도 다른 클래스의 val 영상이 통째로 바뀜. 같은 원본 조각이 train·val에 섞임 | 45° 영상 전체를 val로 고정 | Stretching A/B val 차이(1D-CNN) 7.6%p → 3.9%p, 테스트는 B가 10%p 낮음 (63.3 vs 53.3) | 처음 차이는 분할이 만든 착시 → A 유지. 공정한 비교 기준 확보 → 다음: 입력 잡음부터 |
| 3 | 고정 val에서도 56%. 하체는 책상에 가려 MediaPipe가 추측한 값(잡음) | 상반신 관절(0~22)만 | val CNN 56.0 → 60.2, MLP 56.0 → 57.9. 테스트 변화 없음 | 잡음은 테스트 오류의 주원인 아님. 남은 문제: Writing으로 쏠림 |
| 4 | 대부분을 Writing으로 예측(초기 val에서 Phone 207창 중 151창). 학습 창 Writing 1184 vs Sleeping 234 → 불균형 가설 | 클래스 가중치 N/(K·n_c) (Sleeping 2.67, Writing 0.53) | MLP val 56.0 → 55.8. Phone·Sleeping val 창 정답 여전히 0 | **불균형은 원인이 아님** → 다른 가설 필요 |
| 5 | val 영상을 바꾸면 쏠리는 클래스만 바뀜(Writing → Typing). 몸 방향이 카메라에 따라 −80° ~ +13° | 창 단위 회전 정규화 (어깨선을 정면으로) | 전신 val MLP 56.0 → 57.8, CNN 56.0 → 58.5, LSTM 56.3 → 59.0. 테스트 합계 같음 (단 Typing 4→6, Writing 5→3) | 카메라 각도는 **원인의 일부**. Phone은 여전히 0 → 다음: 모델이 시간 정보를 못 쓰나? |
| 6 | 입력·손실을 바꿔도 Phone 0/6. MLP는 (30, 99)를 펼치면서 시간 순서를 잃어 손의 짧은 움직임을 못 본다는 가설 | 모델 MLP → 1D-CNN·LSTM (시간축 유지) | val MLP 56.0 · CNN 56.0 · LSTM 56.3, 테스트 66.7 · 63.3 · 53.3, Phone 모두 0/6. val 최고 조합(CNN 상반신 + 가중치, 61.7)도 테스트는 66.7 | 차이가 표준편차 안 → 가설 기각, **Baseline MLP 유지**. 병목은 입력(손가락·물체) |
| 7 | 모든 설정에서 테스트 Phone 0/6 (Writing·Stretching으로 오분류) | (평가 이후) 손가락 관절 + 휴대폰 위치 입력 | Phone 0/6 → 5/6, 테스트 66.7 → 83.3 | 진단 확인. 단 손이 안 잡힌 구간(Typing 1:38)은 새로 틀림 |
| 8 | 손이 안 잡힌 창(손 입력 = 0)에서 손·폰 모델이 틀림 | (평가 이후) 손 검출률 < 0.5인 창은 Pose 모델 확률 사용 | 테스트 3 seed 합 MLP 25 → 27/30, CNN 25 → 23/30 | 모델마다 반대 → 일관된 개선 아님. 다음: 손 없는 창을 학습에서 보게 |
| 9 | 손 없는 창은 학습의 7.5%뿐 → 0 입력을 처음 봐서 아무렇게나 답한다는 가설 | (평가 이후) 학습 때 창의 30%에서 손 입력을 0으로 지움 | val MLP 57.2 → 56.0 (CNN 69.7 → 65.8), 테스트 25 → 21/30 (CNN 23/30), Phone 5 → 3/6 (CNN 2/6) | **가설 기각**. 정보가 화면에 없음 → 데이터 쪽(손이 보이게 촬영, 손 부분을 잘라 다시 검출) |

### 한계
- 0.5초 넘게 가려진 관절은 보간하지 않고 원래 값 유지
- MediaPipe 3D 좌표는 골반 중심이라 점프·이동 궤적이 없음
- dance2에서 실제로 뒤돈 약 9프레임도 P3가 오검출로 보고 뒤집음 (MediaPipe가 얼굴까지 거울처럼 뒤집어 데이터만으로 구분 불가)

---

## 2. Desk Study Action Recognition

책상 앞에서 하는 행동 5가지를 **MediaPipe 신체 키포인트만으로** 분류합니다.
스터디 타이머 앱은 타이머가 켜진 시간만 기록할 뿐 실제로 공부했는지는 모릅니다. 포즈로 행동을 분류하면 화면을 녹화하지 않고도 집중 시간과 딴짓 시간을 기록할 수 있습니다.

### 라벨 정의

| 클래스 | 라벨 규칙 |
|---|---|
| Phone (휴대폰) | 휴대폰을 얼굴 높이로 들거나 책상에 두고 보며 화면을 만짐 |
| Sleeping (졸기) | 고개를 옆으로 돌려 책상에 엎드리거나, 의자에 뒤로 기대 눈을 감음 |
| Stretching (기지개) | 앉은 채로 두 팔을 머리 위·옆으로 뻗음 |
| Typing (타이핑) | 두 손이 키보드 위에서 번갈아 움직임 |
| Writing (필기) | 펜을 쥐고 종이 위에서 손이 움직임 |

- 촬영할 때 행동 사이에 3초씩 멈추고, `data/youtube_list.csv`에 행동별 시작·끝 시각을 적어 **전환 동작은 잘라냄**
- 라벨 번호는 폴더 이름의 알파벳 순서 (`data/dataset/labels.json`: Phone 0 … Writing 4)
- 얼굴을 팔에 묻고 엎드린 자세는 검출률이 0~67%라 제외하고, 고개를 옆으로 돌린 자세로 다시 촬영 (아래 "품질 기준")

### 데이터

| 구분 | 출처 | 구간 수 | 쓰임 |
|---|---|---|---|
| 학습 | 직접 촬영 측면·정면 영상 + YouTube 공부 영상 4개 | 24 | 학습 |
| 검증 (val) | 직접 촬영 **45° 영상 전체** (`data/val_split.json`으로 고정) | 5 (클래스당 1) | epoch 선택 |
| 테스트 | **다른 장소·옷·카메라 높이**에서 따로 촬영한 정면 영상 | 10 (클래스당 2) | 최종 평가 |
| 어려운 조건 테스트 | 근접·저각도 옛 영상 (Phone, Sleeping) | 2 | 참고용 |

- 클래스별 구간 수 (학습+val): Phone 3, Sleeping 6, Stretching 5, Typing 6, Writing 9 → 1초 창 기준 train 3126 / val 747
- 키포인트: MediaPipe BlazePose world landmarks (`model_complexity=2`), 30fps, `npz["data"]` = `[frame, landmark, x, y, z, visibility]`
- **품질 기준** (`data/youtube_quality.csv`): 검출률 ≥ 90%, 팔 관절 visibility ≥ 0.5, 10초 이상. 미달 구간은 `data/excluded_keypoints/`로 뺌
- 원본 영상은 개인정보·저작권 때문에 올리지 않았고, **키포인트부터 다시 실행**할 수 있습니다.
- 한계: 학습·테스트 모두 **같은 사람**(본인)이 등장합니다. 장소·옷·카메라는 다르지만 사람은 독립이 아닙니다.

### 실행 (키포인트가 들어 있으므로 2)부터 바로 실행 가능)

```bash
# 1) (영상이 있을 때만) 영상 구간 → 키포인트 + 품질 검사
#    data/youtube_list.csv 의 각 줄(클래스, 영상, 시작, 끝, split)을 읽어 추출
#    → data/raw_keypoints | test_keypoints | hard_test_keypoints/<Class>/*.npz
python scripts/p1_youtube.py

# 2) 키포인트 → 학습 데이터 (30프레임 창, 15프레임 간격, val은 data/val_split.json의 영상)
python scripts/p2_create_dataset.py

# 3) Baseline MLP 학습 → checkpoints/best_mlp.pth
python scripts/p3_train_mlp.py

# 4) 테스트 영상 전체 평가 → results/confusion_matrix.png, classification_report.txt, test_predictions.csv
python scripts/p5_evaluate.py

# 5) 테스트 영상 1개 예측 (모든 창의 확률 평균) + Viser 3D 재생
python scripts/p4_predict.py data/test_keypoints/Writing/yt_test1_front_0.npz

# 6) 비교 실험 (모델 3종 × 관절 2종 × 클래스 가중치 × 회전 정규화, seed 3개) → results/experiments/final_A/
python scripts/p6_experiments.py --class-weight --norm --tag final_A
#    스트레칭 데이터 변형(잘라 쓴 구간 A vs 전체 B) 비교 → results/experiments/final_B/
python scripts/p6_make_variant.py stretch_full
python scripts/p6_experiments.py --norm --raw-dir data/variants/stretch_full --tag final_B

# 7) (테스트 원본 영상이 있을 때만) 데모 영상: 1초 창 예측 라벨을 영상 위에 표시 → results/demo/
python scripts/p7_demo_video.py test1_front.mp4

# 8) (평가 이후) 손가락 관절·휴대폰 위치 추가 실험
#    추출은 원본 영상이 있을 때만 필요 (결과 npz가 data/hand_keypoints/에 들어 있음)
python scripts/p8_extract_hands_phone.py --split train   # + --split test
python scripts/p8_experiments.py                          # → results/experiments/hands_phone/
python scripts/p8_experiments.py --save-model             # MLP Pose+손+폰, seed 0 → checkpoints/mlp_hands_phone.pth
python scripts/p7_demo_video.py test1_front.mp4 --hands   # 손·폰 모델 데모 영상 (원본 영상이 있을 때만)
python scripts/p9_hand_fallback.py                       # 손이 안 보이는 창은 Pose 모델로 → results/experiments/hand_fallback/
python scripts/p10_hand_dropout.py                       # 학습 때 손 입력 30% 지우기 → results/experiments/hand_dropout/
```

CPU에서 2)~4)는 몇 분, 6)은 설정 24개 × seed 3개라 1시간 정도 걸립니다.

### 결과

**Baseline MLP** (p2 → p3 → p5, seed 42): val 56.0%, 테스트 영상 6/10 (60%), 창 단위 55.4%

![Baseline 혼동행렬](results/confusion_matrix.png)

**비교 실험** (seed 0·1·2 평균 ± 표준편차, 전체 표: `results/experiments/final_A/summary.md`)

| 설정 | 파라미터 | val (%) | 테스트 영상 (%) |
|---|---|---|---|
| MLP 전신 (Baseline과 같은 구조) | 388,869 | 56.0 ± 0.1 | 66.7 ± 4.7 |
| MLP 상반신 (관절 0~22) | 273,669 | 57.9 ± 1.9 | 66.7 ± 9.4 |
| 1D-CNN 전신 | 52,869 | 56.0 ± 1.4 | 63.3 ± 4.7 |
| 1D-CNN 상반신 | 43,269 | 60.2 ± 1.7 | 60.0 ± 8.2 |
| 1D-CNN 상반신 + 클래스 가중치 | 43,269 | **61.7 ± 0.4** | 66.7 ± 4.7 |
| MLP 전신 + 클래스 가중치 | 388,869 | 55.8 ± 0.2 | 63.3 ± 9.4 |
| MLP 전신 + 회전 정규화 | 388,869 | 57.8 ± 1.6 | 66.7 ± 4.7 |
| 1D-CNN 전신 + 회전 정규화 | 52,869 | 58.5 ± 2.4 | 66.7 ± 4.7 |

테스트 영상은 10개라 1개 = 10%p입니다. 표준편차 안의 차이는 "차이 없음"으로 봅니다.

### 실험의 흐름 (진단 → 바꾼 것 → 결과 → 해석)

| 진단 | 바꾼 것 | 결과 | 해석 |
|---|---|---|---|
| 얼굴을 묻고 엎드리면 검출 0~15% → 빈 프레임이 이어 붙어 가짜 움직임 | 품질 기준 + 고개를 옆으로 돌려 재촬영 | 검출 99~100%, 테스트 Sleeping 5/6 | 데이터 품질이 먼저 |
| 무작위 val 분할은 파일 1개만 바뀌어도 val 영상이 통째로 바뀜 (A/B 비교 불가, 같은 영상 조각이 train·val에 섞임) | val을 45° 영상 전체로 고정 | A/B 차이 7.6%p → 3.9%p, 테스트는 B가 더 낮음 | 처음 차이는 분할이 만든 착시 → 잘라 쓴 A 유지 |
| 하체는 책상에 가려 MediaPipe 추측값 | 상반신 관절(0~22)만 사용 | 1D-CNN val 56.0 → 60.2 | 잡음 입력 제거 |
| 대부분을 Writing으로 예측 (학습 창 Writing 1184 vs Sleeping 234) | 클래스 가중치 CrossEntropy | MLP val 56.0 → 55.8 | 불균형은 원인이 아님 |
| val 영상을 바꾸면 쏠리는 클래스만 바뀜 (Writing → Typing). world 좌표 축이 카메라 기준 (측면 −80°, 45° +13°, 정면 −11°) | 1초 창마다 어깨선을 정면으로 돌리는 회전 정규화 | 전신 val +1.8~2.7%p, 테스트 합계 같음 (단 Typing 4→6, Writing 5→3) | 카메라 각도는 원인의 일부 |
| 테스트 Phone 0/6 (Writing·Stretching으로 오분류) | (평가 이후) 손가락 관절 + 휴대폰 위치 입력 추가 | Phone 0/6 → 5/6, 테스트 66.7 → 83.3 (아래) | 진단 확인. 손이 안 보이는 구간은 새로 틀림 |
| 손 입력 추가 후 손이 거의 안 잡힌 구간(Typing 1:38, 손 검출 3%)을 새로 틀림 | (평가 이후) 손 검출률 < 0.5인 창은 Pose 모델 확률 사용 | 테스트 3 seed 합 MLP 25 → 27/30, CNN 25 → 23/30 | 모델마다 반대 → 일관된 개선 아님 |
| 손 없는 창을 학습 때 거의 못 봐서(학습 창의 7.5%) 0 입력에 아무렇게나 답한다는 가설 | (평가 이후) 학습 때 창의 30%에서 손 입력을 0으로 지움 | val MLP 57.2 → 56.0, CNN 69.7 → 65.8; 테스트 25 → 21/30, 25 → 23/30; Phone 5 → 3/6, 2/6 | 가설 기각. 손 없는 창은 정보 자체가 부족 → 데이터 쪽(손이 보이게 촬영)으로 풀어야 함 |

### 한계
- **Phone ↔ Writing ↔ Typing**: 앉아서 고개 숙이고 손이 책상 근처인 자세가 같고, 차이는 손가락 움직임뿐이라 Pose 33점으로는 구분이 어렵습니다. Phone은 학습 영상도 가장 적습니다(3구간).
- 테스트가 10구간이라 숫자가 크게 흔들립니다. 모든 실험을 seed 3개로 반복했습니다.
- 학습·테스트에 같은 사람이 등장합니다.
- `results/experiments/` 바로 아래 파일은 val을 고정하기 전(무작위 분할) 결과로, 비교 기록용입니다.

### 평가 이후 변경 사항 (12/17 서술형 평가 이후)
위 내용(Baseline, 비교 실험 final_A/B)은 평가 때와 같습니다. 평가 이후에 아래만 추가했습니다.

1. **데모 영상 스크립트 (`p7_demo_video.py`)** — 테스트 영상 위에 1초 창 예측·정답·클래스별 확률을 표시. 모델과 결과는 바꾸지 않음(6/10, p5와 같음). 데모 영상은 얼굴이 나와 저장소에 올리지 않음.
2. **손가락 관절 + 휴대폰 위치 실험 (`p8_extract_hands_phone.py`, `p8_experiments.py`)**
   - 왜: 모든 설정에서 테스트 Phone이 0/6이었고, 원인을 "손가락·폰 정보가 Pose에 없음"으로 진단했기 때문.
   - 무엇: MediaPipe Hands(양손 21점, 손 중심 미터 좌표)와 물체 검출(EfficientDet-Lite0, COCO "cell phone")을 Pose와 같은 프레임 번호로 추출해 입력에 붙임. 데이터·val·테스트·학습 설정·seed는 그대로 두고 **입력만** 바꿔 Pose / +손 / +휴대폰 / +둘 다를 비교.
   - 결과 (seed 0·1·2 평균, 전체 표: `results/experiments/hands_phone/summary.md`):

     | 입력 | 모델 | val (%) | 테스트 구간 (%) | Phone | Sleeping | Typing | Writing |
     |---|---|---|---|---|---|---|---|
     | Pose | MLP | 56.0 ± 0.1 | 66.7 ± 4.7 | 0/6 | 5/6 | 4/6 | 5/6 |
     | + 손 | MLP | 58.8 ± 1.8 | 73.3 ± 9.4 | 3/6 | 4/6 | 5/6 | 4/6 |
     | + 폰 | MLP | 53.9 ± 0.2 | 46.7 ± 4.7 | 1/6 | 3/6 | 1/6 | 4/6 |
     | + 손 + 폰 | MLP | 57.2 ± 1.7 | **83.3 ± 12.5** | **5/6** | 4/6 | 5/6 | 5/6 |
     | + 손 + 폰 | 1D-CNN | 69.7 ± 1.3 | **83.3 ± 9.4** | **5/6** | 4/6 | 6/6 | 4/6 |

   - 데모 영상 두 개 모두 모델 입력인 몸 관절 33개를 화면에 그림(p7이 같은 설정의 MediaPipe Pose로 화면 좌표를 다시 검출, 예측에는 쓰지 않음).
   - 손·폰 모델 데모 영상 (추가): seed 0으로 미리 정해 학습한 MLP Pose+손+폰으로 같은 테스트 영상에 예측과 손 21점·휴대폰 상자를 표시. 구간 7/10 정답(휴대폰 0:38·타이핑 3:00을 새로 맞힘, 손이 화면 밖인 타이핑 1:38은 새로 틀림). 원래 Baseline 데모 영상은 그대로 둠.
   - 해석: 손 + 폰을 함께 넣으면 Phone 0/6 → 5/6 (진단 확인). 폰 위치만 넣으면 폰을 쓰지 않는 장면에서도 폰이 검출되어 오히려 나빠짐. 손이 안 보이는 졸기 구간은 5/6 → 4/6으로 떨어짐. Baseline과 데모 영상은 바꾸지 않음.
3. **손이 안 보일 때의 두 시도 (`p9_hand_fallback.py`, `p10_hand_dropout.py`)** — 2.에서 손이 거의 안 잡힌 구간을 새로 틀린 것을 모델 쪽에서 고쳐 보려 함. 둘 다 p8과 같은 데이터·val·학습 설정·seed 0·1·2이고, 손을 쓰지 않은 행·지우지 않은 행은 p8과 같은 숫자.
   - **넘기기 (p9)**: 창(30프레임)마다 손 검출률 r(한 손이라도 잡힌 프레임 비율)이 0.5 미만이면 Pose 모델, 아니면 Pose+손+폰 모델의 확률을 사용. 기준 0.5는 미리 정함(val로 고른 값도 같은 결과, val 구간 정확도는 모든 기준에서 같아 구분하지 못함).
   - **손 지우기 (p10)**: Pose+손+폰 모델을 학습할 때 창마다 확률 0.3으로 손 입력(손 관절·검출 여부·폰~손목 거리)을 0으로 지움. 0.3은 미리 정함.
   - 결과 (테스트 구간, seed 3개 평균; 클래스별·합은 3 seed 합. 전체 표: `results/experiments/hand_fallback/summary.md`, `hand_dropout/summary.md`):

     | 설정 | 모델 | val 창 (%) | 테스트 구간 (%) | Phone | Sleeping | Typing | 합 | 손 없는 창 정답 |
     |---|---|---|---|---|---|---|---|---|
     | Pose+손+폰 (p8) | MLP | 57.2 ± 1.7 | 83.3 ± 12.5 | 5/6 | 4/6 | 5/6 | 25/30 | 120/294 |
     | 넘기기 (p9) | MLP | (같은 모델) | **90.0 ± 8.2** | 5/6 | 5/6 | 6/6 | **27/30** | 146/294 (Pose 모델) |
     | 손 지우기 0.3 (p10) | MLP | 56.0 ± 1.5 | 70.0 ± 14.1 | 3/6 | 5/6 | 3/6 | 21/30 | 74/294 |
     | Pose+손+폰 (p8) | 1D-CNN | 69.7 ± 1.3 | 83.3 ± 9.4 | 5/6 | 4/6 | 6/6 | 25/30 | 157/294 |
     | 넘기기 (p9) | 1D-CNN | (같은 모델) | 76.7 ± 4.7 | 5/6 | 3/6 | 5/6 | 23/30 | 128/294 (Pose 모델) |
     | 손 지우기 0.3 (p10) | 1D-CNN | 65.8 ± 1.6 | 76.7 ± 4.7 | 2/6 | 5/6 | 5/6 | 23/30 | 137/294 |

   - 해석: 넘기기는 MLP에서만 도움(손 없는 창에서 MLP는 Pose 모델이 더 정확, CNN은 손·폰 모델이 더 정확)이고 차이도 30회 중 ±2라 일관된 개선이 아님. 손 지우기는 val부터 떨어지고 Phone이 무너졌으며(손 단서를 덜 쓰게 됨) 손 없는 창도 나아지지 않아 **가설 기각**. 손이 안 보이는 창의 실패는 "0 입력을 처음 봐서"가 아니라 **구분할 정보가 화면에 없어서**로 보이며, 다음 단계는 모델이 아니라 데이터 쪽(손이 보이도록 카메라 높이·각도, 손 부분을 잘라 다시 검출)이다. 데모 모델은 바꾸지 않음.

---

## 폴더 구조

```
README.md
requirements.txt
scripts/
  ex2_mnist.py                [MNIST] 수업 원본 Baseline (TODO에 내 모델)
  my_mnist.py                 [MNIST] 두 모델 학습·비교 (메인)
  my_mnist_models.py          [MNIST] 모델 정의 + 손글씨 전처리
  compare_models.py           [MNIST] 학습된 모델 비교
  predict_my_digits.py        [MNIST] 내 손글씨 분류
  p1_create_raw_keypoints.py  [Processing] YouTube 다운로드 + 키포인트 추출
  p1_2_post_processing.py     [Processing] 수업에서 제공된 후처리
  p1_3_pipeline.py            [Processing] 11단계 후처리
  p1_4_evaluate.py            [Processing] 지표 + 그림
  p1_5_make_video.py          [Processing] 비교 영상
  p1_extract_local.py         [기말] 폴더별 영상 → 키포인트 (초기 버전)
  p1_youtube.py               [기말] 구간 목록(csv) → 키포인트 + 품질 검사
  p2_create_dataset.py        [기말] 학습 데이터 생성 (val 고정 지원)
  p3_train_mlp.py             [기말] Baseline MLP 학습
  p4_predict.py               [기말] 영상 1개 예측 데모
  p5_evaluate.py              [기말] 테스트 전체 평가 + 혼동행렬
  p6_experiments.py           [기말] 비교 실험 (모델·관절·가중치·정규화·반전, seed 3개)
  p6_make_variant.py          [기말] 데이터 변형(A/B) 폴더 생성
  p7_demo_video.py            [기말] 데모 영상 (테스트 영상 + 예측 라벨)
  p8_extract_hands_phone.py   [기말·평가 이후] 손가락 관절 + 휴대폰 위치 추출
  p8_experiments.py           [기말·평가 이후] Pose vs +손 vs +휴대폰 비교 (--save-model: 데모용 모델 저장)
  p9_hand_fallback.py         [기말·평가 이후] 손이 안 보이는 창은 Pose 모델로 넘기기
  p10_hand_dropout.py         [기말·평가 이후] 학습 때 손 입력 지우기 증강
utils/viser_test.py           3D 키포인트 재생 (Viser)
output/mnist_results/         [MNIST] 학습 곡선, 손글씨 결과, results.json, 가중치(.pt)
my_digits/                    [MNIST] 직접 쓴 손글씨 사진 (파일 이름 = 정답)
data/
  raw_keypoints/dance*.npz    [Processing] 춤 영상 3개 키포인트
  raw_keypoints/<Class>/      [기말] 학습·검증 키포인트
  test_keypoints/<Class>/     [기말] 테스트 키포인트
  hard_test_keypoints/<Class>/[기말] 어려운 조건 테스트
  excluded_keypoints/<Class>/ [기말] 품질 기준 미달로 뺀 구간
  alt_keypoints/<Class>/      [기말] 데이터 변형 B용 (스트레칭 전체 구간)
  youtube_list.csv            [기말] 구간 목록 (클래스, 영상, 시작, 끝, 각도, split)
  youtube_quality.csv         [기말] 구간별 검출률·visibility
  val_split.json              [기말] 고정 val 영상
  hand_keypoints/<split>/<Class>/  [기말·평가 이후] 손 21점×2, 휴대폰 [점수, x, y, w, h]
  hand_quality.csv            [기말·평가 이후] 구간별 손·휴대폰 검출률
  dataset/labels.json         [기말] 라벨 번호
results/
  processing/                 [Processing] 지표 CSV, 그림(fig1~6), Unity 비교 스틸
  confusion_matrix*.png, classification_report.txt, test_predictions.csv   [기말] Baseline 평가
  experiments/final_A/, final_B/   [기말] 비교 실험 표·혼동행렬
  experiments/hands_phone/    [기말·평가 이후] 손·휴대폰 입력 비교
  experiments/hand_fallback/, hand_dropout/  [기말·평가 이후] 손이 안 보일 때의 두 시도
checkpoints/best_mlp.pth      [기말] 학습된 Baseline MLP
checkpoints/mlp_hands_phone.pth  [기말·평가 이후] MLP Pose+손+폰 (seed 0, 손·폰 데모용)
```
