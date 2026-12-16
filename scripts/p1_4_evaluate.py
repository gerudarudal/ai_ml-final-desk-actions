# scripts/p1_4_evaluate.py
# 후처리 결과 평가: 단계별 지표 + 필터 비교(P6) + 바닥 보정 비교(P8·P9) + 같은 춤 3개 영상 간 유사도 + 그림
# 지표는 모두 30fps 기준 (60fps 원본은 프레임을 솎아서 계산)
#
# 먼저 p1_3_pipeline.py 를 실행해서 data/processed/pipeline/ 을 만들어 둘 것.
# 출력 : results/processing/stage_metrics.csv    영상 × 단계별 지표
#        results/processing/filter_compare.csv   smoothing 필터 4종 비교
#        results/processing/cross_video.csv      영상 쌍별 DTW 거리 (처리 전/후)
#        results/processing/fig*.png             보고서용 그림
#
# 지표 (모두 작을수록 좋음, facing/body_size 제외)
#   missing_frames : 미검출로 빠진 프레임 수
#   lr_flips       : 골반·어깨 방향이 한 프레임에 90° 넘게 뒤집힌 횟수 (좌우 뒤바뀜)
#   spike_frames   : 한 프레임 사이 관절 이동이 0.3m(=9m/s) 넘는 프레임 수
#   jitter_mm      : 관절 가속도 크기 평균 |p[t+1]-2p[t]+p[t-1]| (mm/frame²)
#   bone_cv_%      : 팔다리 뼈 8개의 길이 변동계수 평균
#   below_floor_%  : 바닥(y<-1mm) 아래 관절 비율
#   clamped_%      : 바닥 아래 값을 0으로 잘라낸(형태가 왜곡된) 프레임 비율
#   facing_deg     : 영상 평균 방향이 카메라 정면 기준에서 벗어난 각도 (정규화 후 0°)
#   body_size_m    : 척추+허벅지+정강이 길이

import os
import sys
from glob import glob
from importlib import import_module

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, butter, filtfilt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

pp = import_module("p1_2_post_processing")
pl = import_module("p1_3_pipeline")

OUT_DIR = os.path.join(ROOT, "results", "processing")
os.makedirs(OUT_DIR, exist_ok=True)

SPIKE_M = 0.3
LIMB_BONES = [(11, 13), (12, 14), (13, 15), (14, 16), (23, 25), (24, 26), (25, 27), (26, 28)]
BODY = list(range(11, 33))  # 얼굴 제외 몸 관절 (영상 간 비교용)
CONNECTIONS = [
    (11, 12), (12, 14), (14, 16), (11, 13), (13, 15),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32), (27, 31), (28, 32),
]
STAGE_LABEL = {
    "S0_raw": "원본", "provided": "제공 방법", "S1_timeline": "P1 프레임복원",
    "S2_fps": "P2 fps통일", "S3_lr_swap": "P3 좌우교정", "S4_visibility": "P4 신뢰도",
    "S5_despike": "P5 튀는값", "S6_smooth": "P6 smoothing", "S7_bone": "P7 뼈길이",
    "S8_ground": "P8·9 바닥", "S9_facing": "P10 방향", "S10_scale": "P11 크기",
}

# 색: 처리 전 = 주황, 처리 후(우리) = 파랑, 제공된 방법 = 회색
C_BEFORE, C_AFTER, C_PROVIDED = "#eb6834", "#2a78d6", "#8a8984"
C_TEXT, C_MUTED, C_GRID, C_SHADE = "#0b0b0b", "#52514e", "#e4e3df", "#f1efe9"
plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False,
    "axes.edgecolor": C_MUTED, "axes.labelcolor": C_TEXT,
    "xtick.color": C_MUTED, "ytick.color": C_MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": C_GRID, "grid.linewidth": 0.8,
    "font.size": 9, "axes.titlesize": 10, "figure.dpi": 200,
    "legend.frameon": False, "legend.fontsize": 8,
})


# ---------------------------------------------------------------
# 지표
# ---------------------------------------------------------------
def lr_flips(seq):
    n = 0
    for a, b in [(23, 24), (11, 12)]:
        ang = pl.pair_angle(seq, a, b)
        n += int((pl.ang_diff(ang[1:], ang[:-1]) > np.pi / 2).sum())
    return n


def jitter(seq, joints=slice(None)):
    x = seq[:, joints]
    return float(np.linalg.norm(x[2:] - 2 * x[1:-1] + x[:-2], axis=-1).mean() * 1000)


def bone_lengths(seq, a, b):
    return np.linalg.norm(seq[:, a] - seq[:, b], axis=1)


def bone_cv(seq):
    return float(np.mean([bone_lengths(seq, a, b).std() / bone_lengths(seq, a, b).mean()
                          for a, b in LIMB_BONES]) * 100)


def facing_deg(seq):
    return float(np.degrees(pl.facing_offset(seq)))


def rel_hip_angle(seq, ref_seq=None):
    """골반 방향을 영상 평균 방향 기준(0°)으로 표시 → 정상 ≈0°, 좌우 뒤바뀜 ≈±180°"""
    ref = seq if ref_seq is None else ref_seq
    a, r = pl.pair_angle(seq, 23, 24), pl.pair_angle(ref, 23, 24)
    mean_r = np.arctan2(np.sin(r).mean(), np.cos(r).mean())
    return np.degrees((a - mean_r + np.pi) % (2 * np.pi) - np.pi)


def clamped_ratio(raw):
    shifted = raw[:, :, 1] - np.minimum(raw[:, 31, 1], raw[:, 32, 1])[:, None]
    return float((shifted < -1e-6).any(axis=1).mean() * 100)


def stage_metrics(seq, missing):
    step = np.linalg.norm(np.diff(seq, axis=0), axis=2).max(axis=1)
    return {
        "frames": len(seq),
        "missing_frames": missing,
        "lr_flips": lr_flips(seq),
        "spike_frames": int((step > SPIKE_M).sum()),
        "jitter_mm": jitter(seq),
        "bone_cv_%": bone_cv(seq),
        "below_floor_%": float((seq[:, :, 1] < -1e-3).mean() * 100),
        "facing_deg": facing_deg(seq),
        "body_size_m": pl.body_size(seq),
    }


# ---------------------------------------------------------------
# P6 smoothing 필터 비교
# ---------------------------------------------------------------
def moving_average(x, w=5):
    k = np.ones(w) / w
    pad = np.pad(x, ((w // 2, w // 2), (0, 0), (0, 0)), mode="edge")
    return np.apply_along_axis(lambda s: np.convolve(s, k, mode="valid"), 0, pad)


def butterworth(x, cutoff=6.0, fs=30, order=4):
    b, a = butter(order, cutoff / (fs / 2))
    return filtfilt(b, a, x, axis=0)


def one_euro(x, fs=30, min_cutoff=1.5, beta=0.3, d_cutoff=1.0):
    """실시간용 One-Euro 필터 (인과 필터 → 지연이 생김)"""
    def alpha(cutoff):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau * fs)
    y = np.empty_like(x)
    y[0] = x[0]
    dx_hat = np.zeros_like(x[0])
    for t in range(1, len(x)):
        dx = (x[t] - x[t - 1]) * fs
        a_d = alpha(d_cutoff)
        dx_hat = a_d * dx + (1 - a_d) * dx_hat
        a = alpha(min_cutoff + beta * np.abs(dx_hat))
        y[t] = a * x[t] + (1 - a) * y[t - 1]
    return y


FILTERS = {
    "이동평균(5f)": moving_average,
    "Savitzky-Golay(9f)": lambda x: savgol_filter(x, pl.SG_WINDOW, pl.SG_POLY, axis=0),
    "Butterworth(6Hz)": butterworth,
    "One-Euro": one_euro,
}


def lag_frames(x, y, max_lag=8):
    """y가 x보다 몇 프레임 늦는지 (오차가 최소인 이동량)"""
    errs = [np.abs(y[s:] - x[:len(x) - s]).mean() for s in range(max_lag + 1)]
    return int(np.argmin(errs))


def compare_filters(seq):
    rows = []
    for name, f in FILTERS.items():
        y = f(seq)
        rows.append({
            "filter": name,
            "jitter_mm": jitter(y),
            "rmse_mm": float(np.sqrt(((y - seq) ** 2).sum(axis=2).mean()) * 1000),
            "lag_frames": lag_frames(seq[:, 15:17].reshape(len(seq), -1),
                                     y[:, 15:17].reshape(len(y), -1)),  # 손목
        })
    return rows


# ---------------------------------------------------------------
# 같은 춤 영상 간 유사도 (DTW)
# ---------------------------------------------------------------
def compare_ground(seq):
    """바닥 보정 방법 비교 (같은 입력에 적용)"""
    toe = np.minimum(seq[:, 31, 1], seq[:, 32, 1])
    g4 = seq[:, pl.FOOT_POINTS, 1].min(axis=1)
    rows = []
    for name, g, clamp in [
        ("제공 방법 (발끝 + clamp)", toe, True),
        ("P8 뒤꿈치·발끝 4점", g4, False),
        ("P8+P9 4점 + 안정화", np.minimum(savgol_filter(g4, pl.GROUND_SG, 2), g4), False),
    ]:
        o = seq.copy()
        o[:, :, 1] -= g[:, None]
        clamped = float((o[:, :, 1] < -1e-6).any(axis=1).mean() * 100)
        if clamp:
            o[:, :, 1] = np.maximum(o[:, :, 1], 0)
        rows.append({"method": name,
                     "added_jitter_mm": jitter(o) - jitter(seq),
                     "below_floor_%": float((o[:, :, 1] < -1e-3).mean() * 100),
                     "clamped_frames_%": clamped if clamp else 0.0})
    return rows


def centered_body(seq):
    root = (seq[:, 23] + seq[:, 24]) / 2
    return seq[:, BODY] - root[:, None]


def dtw_distance(A, B):
    """A (T1,J,3), B (T2,J,3) → DTW 경로상 평균 관절 거리 (cm)"""
    D = np.zeros((len(A), len(B)))
    for j in range(A.shape[1]):
        D += np.linalg.norm(A[:, None, j] - B[None, :, j], axis=2)
    D /= A.shape[1]
    T1, T2 = D.shape
    acc = np.full((T1 + 1, T2 + 1), np.inf)
    steps = np.zeros((T1 + 1, T2 + 1))
    acc[0, 0] = 0
    for i in range(1, T1 + 1):
        for j in range(1, T2 + 1):
            prev = [(acc[i - 1, j - 1], steps[i - 1, j - 1]),
                    (acc[i - 1, j], steps[i - 1, j]),
                    (acc[i, j - 1], steps[i, j - 1])]
            c, s = min(prev, key=lambda p: p[0])
            acc[i, j] = c + D[i - 1, j - 1]
            steps[i, j] = s + 1
    return float(acc[T1, T2] / steps[T1, T2] * 100)


# ---------------------------------------------------------------
# 그림
# ---------------------------------------------------------------
def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, name))
    plt.close(fig)


def draw_skeleton(ax, pts, color):
    for a, b in CONNECTIONS:
        ax.plot([pts[a, 0], pts[b, 0]], [pts[a, 1], pts[b, 1]], color=color, lw=1.8,
                solid_capstyle="round")
    ax.scatter(pts[11:, 0], pts[11:, 1], s=8, color=color, zorder=3,
               edgecolors="white", linewidths=0.6)
    ax.scatter(pts[0, 0], pts[0, 1], s=40, color=color, zorder=3,
               edgecolors="white", linewidths=0.6)


def floor(ax, ymin):
    ax.axhspan(ymin, 0, color=C_SHADE, zorder=0)
    ax.axhline(0, color=C_TEXT, lw=1.2)


def fig_skeleton(data, name, t):
    """원본 / 제공된 방법 / 최종 (정면)"""
    raw, prov, fin = data[name]["S0_raw"], data[name]["provided"], data[name]["S10_scale"]
    t_fin = min(len(fin) - 1, int(round(t * pl.FPS / data[name]["fps"])))
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 3.1), sharey=True)
    for ax, seq, c, title in [(axes[0], raw, C_BEFORE, "원본: 골반이 원점"),
                              (axes[1], prov, C_PROVIDED, "제공된 방법"),
                              (axes[2], fin, C_AFTER, "최종 (12가지 처리)")]:
        floor(ax, -1.2)
        draw_skeleton(ax, seq[t_fin] if seq is fin else seq[t], c)
        ax.set_title(title, color=C_TEXT)
        ax.set_xlim(-0.9, 0.9)
        ax.set_ylim(-1.1, 1.8)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    axes[0].text(0.85, -1.05, "바닥 아래", ha="right", va="bottom", color=C_MUTED, fontsize=8)
    save(fig, "fig1_skeleton.png")


def fig_problems(data, videos, stage_log):
    """문제 확인 (모두 원본 데이터)"""
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.0))

    # (a) 바닥: 가장 낮은 발 높이
    ax = axes[0, 0]
    for v in videos:
        raw = data[v]["S0_raw"]
        ax.plot(raw[:, pl.FOOT_POINTS, 1].min(axis=1), color=C_BEFORE, lw=1, alpha=0.8)
    ax.axhline(0, color=C_TEXT, lw=1.2)
    ax.set_title("① 발이 바닥 아래 (y 약 -0.8m)")
    ax.set_xlabel("frame"); ax.set_ylabel("가장 낮은 발 y (m)")
    ax.set_ylim(-1.0, 0.1)

    # (b) visibility: dance3 다리 관절
    ax = axes[0, 1]
    v = max(videos, key=lambda n: (data[n]["vis"][:, 25:33] < pl.VIS_THRESHOLD).mean())
    vis = data[v]["vis"][:, 23:33].T
    ax.imshow(vis, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.set_yticks(range(10))
    ax.set_yticklabels(["L골반", "R골반", "L무릎", "R무릎", "L발목", "R발목",
                        "L뒤꿈치", "R뒤꿈치", "L발끝", "R발끝"], fontsize=7)
    ax.grid(False)
    ax.set_title(f"② 다리 신뢰도 낮음 ({v}, 진할수록 신뢰)")
    ax.set_xlabel("frame")

    # (c) 좌우 뒤바뀜: 골반 방향
    ax = axes[0, 2]
    v = max(videos, key=lambda n: stage_log[n]["lr_raw"])
    ax.plot(rel_hip_angle(data[v]["S2_fps"], data[v]["S3_lr_swap"]), color=C_BEFORE, lw=1)
    ax.set_title(f"③ 좌우 뒤바뀜 ({v})")
    ax.set_xlabel("frame"); ax.set_ylabel("골반 방향, 평균 기준 (°)")
    ax.set_ylim(-190, 190); ax.set_yticks([-180, -90, 0, 90, 180])

    # (d) 튀는 값
    ax = axes[1, 0]
    v = max(videos, key=lambda n: stage_log[n]["spike_raw"])
    raw = data[v]["S2_fps"]
    step = np.linalg.norm(np.diff(raw, axis=0), axis=2).max(axis=1)
    ax.plot(step, color=C_BEFORE, lw=0.8)
    ax.axhline(SPIKE_M, color=C_TEXT, lw=1, ls="--")
    ax.text(len(step), SPIKE_M, " 0.3m", va="center", fontsize=8, color=C_MUTED)
    ax.set_title(f"④ 튀는 값 ({v})")
    ax.set_xlabel("frame"); ax.set_ylabel("프레임 간 최대 이동 (m)")

    # (e) 떨림
    ax = axes[1, 1]
    v = videos[0]
    raw = data[v]["S2_fps"]
    s = len(raw) // 2
    ax.plot(np.arange(s, s + 60), raw[s:s + 60, 15, 1], color=C_BEFORE, lw=1.2,
            marker="o", ms=2)
    ax.set_title(f"⑤ 관절 떨림 (왼손목, {v})")
    ax.set_xlabel("frame"); ax.set_ylabel("y (m)")

    # (f) 뼈 길이
    ax = axes[1, 2]
    for v in videos:
        raw = data[v]["S0_raw"]
        L = bone_lengths(raw, 23, 25)
        ax.plot(L / np.median(L) * 100, color=C_BEFORE, lw=0.8, alpha=0.8)
    ax.axhline(100, color=C_TEXT, lw=1)
    ax.set_title("⑥ 뼈 길이 변동 (왼허벅지, 3개 영상)")
    ax.set_xlabel("frame"); ax.set_ylabel("중앙값 대비 (%)")
    save(fig, "fig2_problems.png")


def fig_fixes(data, videos, stage_log):
    """처리 전(주황) → 후(파랑), 처리별 한 칸"""
    fig, axes = plt.subplots(2, 4, figsize=(12.8, 5.2))
    d2 = max(videos, key=lambda n: stage_log[n]["lr_raw"])
    d3 = max(videos, key=lambda n: (data[n]["vis"][:, 25:33] < pl.VIS_THRESHOLD).mean())

    def pair(ax, x, before, after, title, ylabel, lb="전", la="후"):
        ax.plot(x, before, color=C_BEFORE, lw=1.1, label=lb)
        ax.plot(x, after, color=C_AFTER, lw=1.6, label=la)
        ax.set_title(title); ax.set_ylabel(ylabel); ax.set_xlabel("frame")
        ax.legend(loc="best")

    # P1 프레임 복원
    ax = axes[0, 0]
    pos_nan, _ = pl.load_npz_full(os.path.join(pl.RAW_KEYPOINTS_DIR, f"{d2}.npz"))
    miss = np.where(np.isnan(pos_nan[:, 0, 0]))[0]
    c = miss[0] if len(miss) else len(pos_nan) // 2
    w = np.arange(max(0, c - 15), min(len(pos_nan), c + 15))
    filled = data[d2]["S1_timeline"]
    ax.plot(w, filled[w, 15, 1], color=C_GRID, lw=1, zorder=0)
    ax.plot(w, pos_nan[w, 15, 1], color=C_BEFORE, lw=0, marker="o", ms=3, label="검출된 프레임")
    ax.plot(w[np.isin(w, miss)], filled[w[np.isin(w, miss)], 15, 1], color=C_AFTER, lw=0,
            marker="s", ms=5, label="보간으로 복원")
    ax.set_title(f"P1 빠진 프레임 복원 ({d2})"); ax.set_xlabel("frame"); ax.set_ylabel("왼손목 y (m)")
    ax.legend()

    # P3 좌우 교정
    ax = axes[0, 1]
    pair(ax, np.arange(len(data[d2]["S2_fps"])),
         rel_hip_angle(data[d2]["S2_fps"], data[d2]["S3_lr_swap"]),
         rel_hip_angle(data[d2]["S3_lr_swap"]),
         f"P3 좌우 뒤바뀜 교정 ({d2})", "골반 방향, 평균 기준 (°)")
    ax.set_ylim(-190, 190); ax.set_yticks([-180, -90, 0, 90, 180])

    # P4 신뢰도 낮은 관절 보간
    ax = axes[0, 2]
    B, A = data[d3]["S3_lr_swap"], data[d3]["S4_visibility"]
    chg = np.linalg.norm(B - A, axis=2)                       # (T,33) 바뀐 양
    j = int(np.argmax(chg[:, 23:33].sum(axis=0))) + 23        # 가장 많이 바뀐 다리 관절
    WIN = 60
    csum = np.convolve(chg[:, j], np.ones(WIN), mode="valid")
    s0 = int(np.argmax(csum))
    w = np.arange(s0, min(len(B), s0 + WIN))
    low = data[d3]["vis"][:, j] < pl.VIS_THRESHOLD
    before, after = B[:, j, 1], A[:, j, 1]
    jname = {23: "왼골반", 24: "오른골반", 25: "왼무릎", 26: "오른무릎", 27: "왼발목", 28: "오른발목",
             29: "왼뒤꿈치", 30: "오른뒤꿈치", 31: "왼발끝", 32: "오른발끝"}[j]
    for t in w[low[w]]:
        ax.axvspan(t - 0.5, t + 0.5, color=C_SHADE, lw=0)
    pair(ax, w, before[w], after[w], f"P4 신뢰도 낮은 관절 보간 ({d3})", f"{jname} y (m)")
    ax.text(0.02, 0.02, "음영 = visibility<0.5", transform=ax.transAxes, fontsize=7, color=C_MUTED)

    # P5 튀는 값 제거
    ax = axes[0, 3]
    b, a = data[d2]["S4_visibility"], data[d2]["S5_despike"]
    diff = np.abs(b - a).max(axis=(1, 2))
    c = int(np.argmax(diff))
    j = int(np.argmax(np.abs(b[c] - a[c]).max(axis=1)))
    w = np.arange(max(0, c - 20), min(len(b), c + 20))
    pair(ax, w, b[w, j, 1], a[w, j, 1], f"P5 튀는 값 제거 ({d2}, 관절 {j})", "y (m)")

    # P6 smoothing
    ax = axes[1, 0]
    v = videos[0]
    b, a = data[v]["S5_despike"], data[v]["S6_smooth"]
    s = len(b) // 2
    w = np.arange(s, s + 60)
    pair(ax, w, b[w, 15, 1], a[w, 15, 1], f"P6 smoothing ({v})", "왼손목 y (m)")

    # P7 뼈 길이
    ax = axes[1, 1]
    b, a = data[v]["S6_smooth"], data[v]["S7_bone"]
    pair(ax, np.arange(len(b)), bone_lengths(b, 23, 25) * 100, bone_lengths(a, 23, 25) * 100,
         f"P7 뼈 길이 고정 ({v})", "왼허벅지 길이 (cm)")

    # P8·P9 바닥: 제공된 방법은 뒤꿈치가 바닥 아래 → 잘림
    ax = axes[1, 2]
    v = max(videos, key=lambda n: clamped_ratio(data[n]["S0_raw"]))
    raw = data[v]["S0_raw"]
    heel_before_clamp = raw[:, [29, 30], 1].min(axis=1) - np.minimum(raw[:, 31, 1], raw[:, 32, 1])
    ours = data[v]["S8_ground"]
    ax.axhline(0, color=C_TEXT, lw=1.2)
    ax.plot(heel_before_clamp * 100, color=C_PROVIDED, lw=1, label="제공 방법 (0 아래는 잘림)")
    ax.plot(ours[:, [29, 30], 1].min(axis=1) * 100, color=C_AFTER, lw=1.2, label="우리 방법")
    ax.set_title(f"P8·9 바닥 기준 개선 ({v})"); ax.set_xlabel("frame"); ax.set_ylabel("뒤꿈치 높이 (cm)")
    ax.legend(loc="upper right")

    # P10·P11 방향·크기
    ax = axes[1, 3]
    for i, n in enumerate(videos):
        f0, s0 = facing_deg(data[n]["S8_ground"]), pl.body_size(data[n]["S8_ground"])
        f1, s1 = facing_deg(data[n]["S10_scale"]), pl.body_size(data[n]["S10_scale"])
        ax.annotate("", xy=(f1, s1), xytext=(f0, s0),
                    arrowprops=dict(arrowstyle="->", color=C_MUTED, lw=0.8))
        ax.scatter(f0, s0, color=C_BEFORE, s=30, zorder=3, label="전" if i == 0 else None)
        ax.scatter(f1, s1, color=C_AFTER, s=30, zorder=3, label="후" if i == 0 else None)
        ax.text(f0, s0, f" {n.split('_')[0]}", fontsize=7, color=C_MUTED, va="bottom")
    ax.set_title("P10·11 방향·크기 정규화"); ax.set_xlabel("정면 기준 방향 차이 (°)"); ax.set_ylabel("체격 (m)")
    ax.legend(loc="center right")
    save(fig, "fig3_fixes.png")


def fig_stage_metrics(df):
    """단계별 지표 (3개 영상 평균)"""
    order = ["S0_raw", "provided"] + pl.STAGES[1:]
    m = df.groupby("stage").mean(numeric_only=True).loc[order]
    cols = [("lr_flips", "좌우 뒤바뀜 (회)"), ("spike_frames", "튀는 프레임 (개)"),
            ("jitter_mm", "떨림 (mm/frame²)"), ("bone_cv_%", "뼈 길이 변동 (%)"),
            ("below_floor_%", "바닥 아래 관절 (%)")]
    fig, axes = plt.subplots(1, len(cols), figsize=(12.8, 2.75), sharey=True)
    y = np.arange(len(order))
    for ax, (c, title) in zip(axes, cols):
        colors = [C_BEFORE if s == "S0_raw" else C_PROVIDED if s == "provided" else C_AFTER
                  for s in order]
        ax.barh(y, m[c], color=colors, height=0.7, edgecolor="white", linewidth=1)
        for yi, v in zip(y, m[c]):
            ax.text(v, yi, f" {v:.1f}", va="center", fontsize=7, color=C_TEXT)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, m[c].max() * 1.3 if m[c].max() > 0 else 1)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([STAGE_LABEL[s] for s in order])
    axes[0].invert_yaxis()
    save(fig, "fig4_stage_metrics.png")


def fig_filters(fdf):
    agg = fdf.groupby("filter", sort=False).mean(numeric_only=True)
    cols = [("jitter_mm", "떨림 (mm/frame²)"), ("rmse_mm", "원래 동작과 차이 (mm)"),
            ("lag_frames", "지연 (frame)")]
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.6), sharey=True)
    y = np.arange(len(agg))
    for ax, (c, title) in zip(axes, cols):
        colors = [C_AFTER if "Savitzky" in n else C_PROVIDED for n in agg.index]
        ax.barh(y, agg[c], color=colors, height=0.65, edgecolor="white", linewidth=1)
        for yi, v in zip(y, agg[c]):
            ax.text(v, yi, f" {v:.1f}", va="center", fontsize=7)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(agg[c].max() * 1.35, 1))
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(agg.index)
    axes[0].invert_yaxis()
    save(fig, "fig5_filters.png")


def fig_cross(cdf):
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    x = np.arange(len(cdf))
    ax.bar(x - 0.18, cdf["raw_cm"], 0.34, color=C_BEFORE, label="원본 (=제공 방법)",
           edgecolor="white", linewidth=1)
    ax.bar(x + 0.18, cdf["final_cm"], 0.34, color=C_AFTER, label="최종",
           edgecolor="white", linewidth=1)
    for xi, (r, f) in enumerate(zip(cdf["raw_cm"], cdf["final_cm"])):
        ax.text(xi - 0.18, r, f"{r:.1f}", ha="center", va="bottom", fontsize=7)
        ax.text(xi + 0.18, f, f"{f:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(cdf["pair"], fontsize=8)
    ax.set_ylabel("DTW 평균 관절 거리 (cm)")
    ax.set_title("같은 춤 영상 간 차이")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(cdf["raw_cm"].max(), cdf["final_cm"].max()) * 1.35)
    ax.legend(loc="upper left", ncol=2)
    save(fig, "fig6_cross_video.png")


# ---------------------------------------------------------------
def main():
    paths = sorted(glob(os.path.join(pl.RAW_KEYPOINTS_DIR, "*.npz")))
    videos = [os.path.splitext(os.path.basename(p))[0] for p in paths]

    data, rows, frows, grows, stage_log = {}, [], [], [], {}
    for v, path in zip(videos, paths):
        stages, log, vis = pl.run_pipeline(path)
        stages["provided"] = pp.create_height_corrected_target(stages["S0_raw"].astype(np.float32))
        fps = log["S2_fps"]["fps_in"]
        stride = max(1, int(round(fps / pl.FPS)))   # 60fps → 2 (지표 비교는 30fps 기준)
        data[v] = {**stages, "vis": vis, "fps": fps}
        n_missing = len(stages["S1_timeline"]) - len(stages["S0_raw"])

        for st in ["S0_raw", "provided"] + pl.STAGES[1:]:
            seq = stages[st][::stride] if st in ("S0_raw", "provided", "S1_timeline") else stages[st]
            row = {"video": v, "stage": st, "fps_in": fps,
                   **stage_metrics(seq, n_missing if st in ("S0_raw", "provided") else 0)}
            row["clamped_%"] = clamped_ratio(stages["S0_raw"]) if st == "provided" else 0.0
            rows.append(row)
        step = np.linalg.norm(np.diff(stages["S2_fps"], axis=0), axis=2).max(axis=1)
        stage_log[v] = {"lr_raw": lr_flips(stages["S2_fps"]),
                        "spike_raw": int((step > SPIKE_M).sum())}

        for r in compare_filters(stages["S5_despike"]):
            frows.append({"video": v, **r})
        for r in compare_ground(stages["S7_bone"]):
            grows.append({"video": v, **r})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "stage_metrics.csv"), index=False,
              encoding="utf-8-sig", float_format="%.3f")
    fdf = pd.DataFrame(frows)
    fdf.to_csv(os.path.join(OUT_DIR, "filter_compare.csv"), index=False,
               encoding="utf-8-sig", float_format="%.3f")

    gdf = pd.DataFrame(grows)
    gdf.to_csv(os.path.join(OUT_DIR, "ground_compare.csv"), index=False,
               encoding="utf-8-sig", float_format="%.3f")

    # 같은 춤 영상 간 DTW
    crows = []
    for i in range(len(videos)):
        for j in range(i + 1, len(videos)):
            a, b = videos[i], videos[j]
            crows.append({
                "pair": f"{a.split('_')[0]}↔{b.split('_')[0]}",
                "raw_cm": dtw_distance(centered_body(data[a]["S2_fps"]),
                                       centered_body(data[b]["S2_fps"])),
                "final_cm": dtw_distance(centered_body(data[a]["S10_scale"]),
                                         centered_body(data[b]["S10_scale"])),
            })
    cdf = pd.DataFrame(crows)
    cdf.to_csv(os.path.join(OUT_DIR, "cross_video.csv"), index=False,
               encoding="utf-8-sig", float_format="%.2f")

    # 그림
    v_show = max(videos, key=lambda n: clamped_ratio(data[n]["S0_raw"]))
    raw = data[v_show]["S0_raw"]
    heel_depth = raw[:, [29, 30], 1].min(axis=1) - np.minimum(raw[:, 31, 1], raw[:, 32, 1])
    t_show = int(np.argmin(heel_depth))  # 제공된 방법에서 뒤꿈치가 가장 깊이 잘리는 프레임
    fig_skeleton(data, v_show, t_show)
    fig_problems(data, videos, stage_log)
    fig_fixes(data, videos, stage_log)
    fig_stage_metrics(df)
    fig_filters(fdf)
    fig_cross(cdf)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    order = ["S0_raw", "provided"] + pl.STAGES[1:]
    print("\n=== 단계별 지표 (3개 영상 평균) ===")
    print(df.groupby("stage").mean(numeric_only=True).loc[order].round(2).to_string())
    print("\n=== 필터 비교 (평균) ===")
    print(fdf.groupby("filter", sort=False).mean(numeric_only=True).round(2).to_string())
    print("\n=== 같은 춤 영상 간 DTW 거리 (cm) ===")
    print(cdf.round(2).to_string(index=False))
    print("\n=== 바닥 보정 방법 비교 (P7 결과에 적용, 평균) ===")
    print(gdf.groupby("method", sort=False).mean(numeric_only=True).round(2).to_string())
    print(f"\n그림 저장: {OUT_DIR}")


if __name__ == "__main__":
    main()
