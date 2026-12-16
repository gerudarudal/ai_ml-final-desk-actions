# scripts/p1_3_pipeline.py
# 3D 모션 데이터 후처리 파이프라인 (Processing 과제)
#
# 제공된 후처리(p1_2: 발 높이 보정)에 더해, 데이터에서 찾은 문제마다 처리 단계를 하나씩 둔다.
#
#   단계          처리                                       해결하는 문제
#   S0 raw        (p1_2 load 그대로)                           미검출 프레임은 빠져 있음
#   S1 timeline   P1  빠진 프레임 복원(시간축 + 선형 보간)          미검출 프레임
#   S2 fps        P2  프레임레이트 통일(→30fps)                   영상마다 fps가 다름(30/60)
#   S3 lr_swap    P3  좌우 뒤바뀜 교정(급변 구간 판정)              좌우 관절 라벨이 뒤바뀜
#   S4 visibility P4  신뢰도 낮은 관절 보간(visibility<0.5)       가려진 관절
#   S5 despike    P5  튀는 값 제거(Hampel 필터 + 보간)             순간이동하는 관절
#   S6 smooth     P6  smoothing(Savitzky-Golay)                관절 떨림  (필터 4종 비교는 p1_4)
#   S7 bone       P7  뼈 길이 고정(중앙값 길이, 방향도 다듬음)        뼈 길이가 프레임마다 변함
#   S8 ground     P8  바닥 기준 개선(뒤꿈치·발끝 4점)               제공 방법의 clamp가 발 모양을 왜곡
#                 P9  바닥 높이 안정화(min(SG(g), g))              바닥 보정이 떨림을 몸 전체로 전파
#   S9 facing     P10 방향 정규화(카메라 정면 기준 회전)            영상마다 몸 방향이 다름
#   S10 scale     P11 크기 정규화(체격을 기준 크기로)               사람마다 체격이 다름  (= final)
#
#   비교 기준(baseline): 제공된 방법 = p1_2.create_height_corrected_target(raw)
#
# 입력 : data/raw_keypoints/*.npz, data/raw_videos/{name}.mp4 (fps 확인용)
# 출력 : data/processed/pipeline/{name}/S0_raw.npy ... S10_scale.npy   (단계별, (T,33,3))
#        data/processed/{name}_provided.npy   제공된 방법만 적용한 결과
#        data/processed/{name}_final.npy / _final.csv   최종 결과 (Unity CSV)
#        data/processed/pipeline/{name}/log.json   단계별 처리 기록(바꾼 프레임 수 등)
#        data/processed/unity/{name}_raw.csv / _provided.csv / _final.csv
#            Unity 비교 재생용 (모두 30fps · 같은 프레임 수 → 캐릭터 3명을 동시에 재생 가능)
#            raw = P1·P2만(시간축·fps 정렬), provided = raw에 제공된 방법, final = P1~P11

import os
import sys
import json
from glob import glob
from importlib import import_module

import cv2
import numpy as np
from scipy.signal import savgol_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

pp = import_module("p1_2_post_processing")  # 제공된 후처리 함수

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
PIPELINE_DIR = os.path.join(PROCESSED_DIR, "pipeline")
UNITY_DIR = os.path.join(PROCESSED_DIR, "unity")

# ---------------------------------------------------------------
# 파라미터
# ---------------------------------------------------------------
FPS = 30                 # P2  모든 영상을 이 fps로 통일
VIS_THRESHOLD = 0.5      # P4  visibility 이 값 미만 → 신뢰 불가
MAX_FILL_GAP = 15        # P4,P5 보간으로 채울 최대 길이(프레임, 0.5초). 더 길면 원래 값 유지
SWAP_JUMP_DEG = 90       # P3  기준 벡터가 한 프레임에 90° 넘게 돌면 뒤바뀜 경계(30fps에서 사람은 불가능)
HAMPEL_HALF = 3          # P5  Hampel 창 반폭(7프레임)
HAMPEL_SIGMA = 3.0       # P5  중앙값에서 3σ(MAD 기반) 이상 벗어나면 이상치
HAMPEL_MIN_DEV = 0.03    # P5  3cm 미만 편차는 이상치로 보지 않음(정지 구간의 과검출 방지)
SG_WINDOW, SG_POLY = 9, 2  # P6 Savitzky-Golay (9프레임 = 0.3초)
GROUND_SG = 9            # P9 바닥 높이 신호를 다듬는 Savitzky-Golay 창
FACING_REF_DEG = 180     # P10 기준 방향: 골반 L→R 벡터가 -x (= 카메라를 정면으로 봄, MediaPipe 기준)
REF_BODY = 1.25          # P11 기준 체격(척추+허벅지+정강이, m). 세 영상 평균(약 1.25m)에 맞춤

# ---------------------------------------------------------------
# BlazePose 관절 정의
# ---------------------------------------------------------------
LR_GROUPS = {  # 좌우 뒤바뀜은 부위별로 따로 판단: (기준 벡터 관절쌍, 교체할 관절쌍들)
    # 순서 중요: 얼굴은 '교정된 어깨'를 기준으로 판단하므로 arms 다음에 처리
    "arms": ((11, 12), [(11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22)]),
    "legs": ((23, 24), [(23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]),
    "face": ((7, 8), [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)]),
}
# 뼈 길이 고정: (부모, 자식) 순서대로 처리 → 몸통(11,12,23,24)은 그대로 두고 팔다리만
LIMB_CHAIN = [
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32),
]
FOOT_POINTS = [29, 30, 31, 32]  # 뒤꿈치 L/R, 발끝 L/R
L_HIP, R_HIP, L_SH, R_SH = 23, 24, 11, 12

STAGES = ["S0_raw", "S1_timeline", "S2_fps", "S3_lr_swap", "S4_visibility", "S5_despike",
          "S6_smooth", "S7_bone", "S8_ground", "S9_facing", "S10_scale"]


# ---------------------------------------------------------------
# 공통 도구
# ---------------------------------------------------------------
def load_npz_full(path):
    """npz → 시간축 전체 (T,33,3) + visibility (T,33). 미검출 프레임은 NaN."""
    d = np.load(path, allow_pickle=True)["data"].astype(np.float64)
    frames = d[:, 0].astype(int)
    first, last = frames.min(), frames.max()
    T = last - first + 1
    pos = np.full((T, 33, 3), np.nan)
    vis = np.zeros((T, 33))
    t = frames - first
    lm = d[:, 1].astype(int)
    pos[t, lm] = d[:, 2:5]
    vis[t, lm] = d[:, 5]
    return pos, vis


def fill_runs(series, mask, max_gap, fallback=None):
    """
    series: (T,) / mask: True인 곳을 앞뒤 값으로 선형 보간.
    max_gap보다 긴 구간은 fallback 값 유지(fallback=None이면 길이 상관없이 보간).
    """
    out = series.copy()
    out[mask] = np.nan
    good = ~mask
    if good.sum() < 2:
        return series.copy()
    idx = np.arange(len(series))
    interp = np.interp(idx, idx[good], series[good])
    # 연속 구간 찾기
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    for s, e in zip(starts, ends):
        if fallback is None or (e - s) <= max_gap:
            out[s:e] = interp[s:e]
        else:
            out[s:e] = fallback[s:e]
    return out


def fill_joints(pos, mask, max_gap, fallback=None):
    """pos (T,33,3), mask (T,33) → 관절·좌표별 fill_runs"""
    out = pos.copy()
    for j in range(pos.shape[1]):
        if not mask[:, j].any():
            continue
        for c in range(3):
            fb = None if fallback is None else fallback[:, j, c]
            out[:, j, c] = fill_runs(pos[:, j, c], mask[:, j], max_gap, fb)
    return out


def mid(seq, a, b):
    return (seq[:, a] + seq[:, b]) / 2


# ---------------------------------------------------------------
# 처리 단계
# ---------------------------------------------------------------
def s1_restore_timeline(pos_nan):
    """P1 미검출 프레임: 시간축에 빈 칸으로 두고 앞뒤 프레임으로 선형 보간"""
    missing = np.isnan(pos_nan[:, :, 0])
    filled = fill_joints(pos_nan, missing, max_gap=None, fallback=None)
    return filled, {"missing_frames": int(missing.all(axis=1).sum())}


def pair_angle(pos, a, b):
    """관절 a→b 벡터의 수평(x-z) 각도(rad). NaN 프레임은 NaN"""
    v = pos[:, b] - pos[:, a]
    return np.arctan2(v[:, 2], v[:, 0])


def ang_diff(a, b):
    """두 각도 차이의 절댓값 (0~π)"""
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def video_fps(name):
    """원본 영상의 fps (영상이 없으면 FPS로 가정)"""
    path = os.path.join(RAW_VIDEO_DIR, f"{name}.mp4")
    if not os.path.exists(path):
        print(f"[경고] {path} 없음 → {FPS}fps로 가정 (60fps 영상이면 결과가 달라짐: p1_create_raw_keypoints.py로 먼저 다운로드)")
        return float(FPS)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return float(fps) if fps > 0 else float(FPS)


def s2_resample_fps(filled, pos_nan, vis, fps):
    """
    P2 프레임레이트 통일: 60fps 영상은 같은 동작이 2배 많은 프레임으로 기록됨
    → smoothing 창·튀는 값 기준·영상 간 비교가 모두 어긋나므로 FPS(30)로 맞춤.
    정수배면 프레임 솎아내기, 아니면 시간축 선형 보간. (NaN/visibility는 가장 가까운 프레임)
    """
    if abs(fps - FPS) < 0.5:
        return filled, pos_nan, vis, {"fps_in": fps, "fps_out": FPS, "frames_in": len(filled),
                                      "frames_out": len(filled)}
    t_out = np.arange(0, (len(filled) - 1) / fps + 1e-9, 1.0 / FPS) * fps   # 원래 프레임 단위 시각
    ratio = fps / FPS
    if abs(ratio - round(ratio)) < 1e-6:
        idx = np.round(t_out).astype(int)
        out = filled[idx]
    else:
        src = np.arange(len(filled))
        out = np.empty((len(t_out),) + filled.shape[1:])
        for j in range(filled.shape[1]):
            for c in range(3):
                out[:, j, c] = np.interp(t_out, src, filled[:, j, c])
        idx = np.round(t_out).astype(int)
    return out, pos_nan[idx], vis[idx], {"fps_in": fps, "fps_out": FPS,
                                         "frames_in": len(filled), "frames_out": len(out)}


def head_torso_yaw(P):
    """얼굴 정면(귀 중심→코)과 몸통 정면(어깨 좌우 × 몸통 위)의 수평 각도 차(도). 정상이면 ±90° 이내"""
    r = P[:, 8] - P[:, 7]
    r = r / np.linalg.norm(r, axis=1, keepdims=True)
    fr = P[:, 0] - mid(P, 7, 8)
    fr = fr - (fr * r).sum(1, keepdims=True) * r
    sr = P[:, R_SH] - P[:, L_SH]
    sr[:, 1] = 0
    up = mid(P, L_SH, R_SH) - mid(P, L_HIP, R_HIP)
    tf = np.cross(sr, up)
    h = np.array([1.0, 0.0, 1.0])
    return np.degrees(np.arctan2(np.cross(tf * h, fr * h)[:, 1], (tf * h * fr * h).sum(1)))


def s3_fix_lr_swap(pos_nan):
    """
    P3 좌우 뒤바뀜 교정 (부위별)
      1) 기준 벡터(골반 L→R 등)가 한 프레임 사이에 90° 넘게 돌면 '뒤바뀜 경계'
      2) 경계 사이를 구간으로 나눔
      3) 구간 평균 방향이 영상 전체 평균 방향과 90° 넘게 반대면 그 구간의 좌우 관절을 교체
    천천히 도는 실제 회전은 경계가 생기지 않으므로 건드리지 않음.
    얼굴만 예외: 기준을 '영상 전체 평균'이 아니라 '같은 프레임의 (교정된) 어깨 방향'으로 둠.
      → 몸 전체가 크게 돈 구간에서 멀쩡한 얼굴을 뒤집던 문제 수정
        (고개는 어깨 대비 90° 넘게 돌 수 없으므로 그보다 크면 뒤바뀜)
    """
    out = pos_nan.copy()
    valid = np.where(~np.isnan(pos_nan[:, 0, 0]))[0]
    report = {}
    for g, ((a, b), pairs) in LR_GROUPS.items():
        ang = pair_angle(pos_nan[valid], a, b)
        if g == "face":
            ref = pair_angle(out[valid], L_SH, R_SH)  # 프레임별 기준: 교정된 어깨 방향
        else:
            ref = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())  # 전체 평균 방향
        jumps = np.where(ang_diff(ang[1:], ang[:-1]) > np.radians(SWAP_JUMP_DEG))[0] + 1
        bounds = np.concatenate([[0], jumps, [len(valid)]])
        L = [p for p, _ in pairs]
        R = [q for _, q in pairs]
        n_frames, n_segments = 0, 0
        for s0, s1 in zip(bounds[:-1], bounds[1:]):
            seg = ang[s0:s1] - (ref[s0:s1] if np.ndim(ref) else ref)  # 기준 대비 각도
            seg_mean = np.arctan2(np.sin(seg).mean(), np.cos(seg).mean())
            if abs(seg_mean) > np.pi / 2:
                idx = valid[s0:s1]
                out[np.ix_(idx, L + R)] = pos_nan[np.ix_(idx, R + L)]
                n_frames += len(idx)
                n_segments += 1
        report[g] = {"boundaries": int(len(jumps)), "swapped_segments": n_segments,
                     "swapped_frames": n_frames}
    # 코(0)는 좌우 쌍이 없어 교체로 고칠 수 없음 → 몸 좌우를 바꾼 프레임에서 얼굴이 몸통 뒤를 보게 됨.
    # 고개는 몸통 대비 90° 넘게 돌 수 없으므로, 그런 프레임은 얼굴 점(0~10)을 귀 선 기준 앞뒤 반전.
    P = out[valid]
    yaw = head_torso_yaw(P)
    bad = np.abs(yaw) > 90
    ec = mid(P, 7, 8)
    r = P[:, 8] - P[:, 7]
    n = np.cross(r, [0.0, 1.0, 0.0])  # 귀 축과 수직인 수평 방향(얼굴 앞뒤)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    face = list(range(11))
    d = ((P[:, face] - ec[:, None]) * n[:, None]).sum(2, keepdims=True)
    P[:, face] = np.where(bad[:, None, None], P[:, face] - 2 * d * n[:, None], P[:, face])
    out[valid] = P
    report["face_mirrored_frames"] = int(bad.sum())
    filled, _ = s1_restore_timeline(out)
    return out, filled, report


def s4_visibility(pos, vis):
    """P4 visibility < 0.5 관절은 신뢰 불가 → 짧은 구간(≤0.5초)은 앞뒤로 보간, 긴 구간은 유지"""
    low = vis < VIS_THRESHOLD
    out = fill_joints(pos, low, MAX_FILL_GAP, fallback=pos)
    # 실제로 보간된 관절-프레임 수
    changed = np.any(np.abs(out - pos) > 1e-9, axis=2)
    return out, {"low_vis_joint_frames": int(low.sum()),
                 "interpolated_joint_frames": int((low & changed).sum()),
                 "kept_long_gaps": int((low & ~changed).sum())}


def hampel_mask(x, half, sigma, min_dev):
    """x (T,) → 이상치 위치 (T,) bool"""
    T = len(x)
    pad = np.pad(x, half, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1)  # (T, 2h+1)
    med = np.median(win, axis=1)
    mad = 1.4826 * np.median(np.abs(win - med[:, None]), axis=1)
    dev = np.abs(x - med)
    return (dev > sigma * mad) & (dev > min_dev)


def s5_despike(pos):
    """P5 Hampel 필터로 튀는 값 검출 → 해당 관절을 앞뒤 값으로 보간"""
    mask = np.zeros(pos.shape[:2], dtype=bool)
    for j in range(33):
        for c in range(3):
            mask[:, j] |= hampel_mask(pos[:, j, c], HAMPEL_HALF, HAMPEL_SIGMA, HAMPEL_MIN_DEV)
    out = fill_joints(pos, mask, MAX_FILL_GAP, fallback=pos)
    return out, {"outlier_joint_frames": int(mask.sum()),
                 "outlier_frames": int(mask.any(axis=1).sum())}


def s6_smooth(pos):
    """P6 Savitzky-Golay: 9프레임 창에서 2차 다항식으로 근사 (위상 지연 없음)"""
    return savgol_filter(pos, SG_WINDOW, SG_POLY, axis=0), {"window": SG_WINDOW, "poly": SG_POLY}


def s7_fix_bones(pos):
    """
    P7 팔다리 뼈 길이를 영상 전체 중앙값으로 고정 (몸통에서 바깥쪽 순서로)
    팔이 카메라를 향하면 아래팔이 1~2cm로 짧게 잡혀 방향이 불안정 → 그대로 늘리면 손목이 튐.
    그래서 뼈 방향(단위벡터)도 시간축으로 다듬은 뒤 길이를 적용.
    """
    out = pos.copy()
    lengths = {}
    for parent, child in LIMB_CHAIN:
        L = np.median(np.linalg.norm(pos[:, child] - pos[:, parent], axis=1))
        d = pos[:, child] - pos[:, parent]                 # 원래 방향
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        d = savgol_filter(d, SG_WINDOW, SG_POLY, axis=0)   # 방향 다듬기
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        out[:, child] = out[:, parent] + d * L             # 새 부모 위치 + 고정 길이
        lengths[f"{parent}-{child}"] = round(float(L), 4)
    return out, {"bone_lengths_m": lengths}


def ground_signal(pos, points):
    return pos[:, points, 1].min(axis=1)


def s8_ground(pos):
    """
    P8  바닥 기준: 발끝(31,32)만이 아니라 뒤꿈치·발끝 4점 중 최저점 → clamp 없이도 땅 아래 관절 없음
    P9 바닥 높이 안정화: 제공된 방법은 매 프레임 발 높이를 그대로 빼서 발의 떨림이 몸 전체로 퍼짐.
        바닥 신호를 Savitzky-Golay로 다듬되, 다듬은 값이 실제 최저점보다 높으면(=발이 땅에 박힘)
        실제 최저점을 사용 → min(SG(g), g). 땅 아래 관절 0, 떨림 전파는 감소.
    """
    g = ground_signal(pos, FOOT_POINTS)
    g_stable = np.minimum(savgol_filter(g, GROUND_SG, 2), g)
    out = pos.copy()
    out[:, :, 1] -= g_stable[:, None]
    return out, {"ground_points": FOOT_POINTS, "sg_window": GROUND_SG,
                 "stabilized_frames": int((g_stable < g - 1e-9).sum())}


def facing_angle(pos):
    """골반 벡터(왼→오른) 각도(rad), y축 기준. 0이면 골반이 +x 방향 = 정면이 ±z"""
    v = pos[:, R_HIP] - pos[:, L_HIP]
    return np.arctan2(v[:, 2], v[:, 0])


def facing_offset(pos):
    """영상 평균 방향이 기준 방향(FACING_REF_DEG)에서 벗어난 각도(rad, -π~π)"""
    a = facing_angle(pos)
    mean_a = np.arctan2(np.sin(a).mean(), np.cos(a).mean())
    return (mean_a - np.radians(FACING_REF_DEG) + np.pi) % (2 * np.pi) - np.pi


def s9_facing(pos):
    """P10 영상 평균 방향(원형 평균)을 기준 방향으로 회전. 프레임별이 아니라 전체 한 번 → 회전 동작은 보존"""
    off = facing_offset(pos)
    c, s = np.cos(off), np.sin(off)
    # y축 기준 -off 회전 (x,z 평면)
    x, z = pos[..., 0], pos[..., 2]
    out = pos.copy()
    out[..., 0] = c * x + s * z
    out[..., 2] = -s * x + c * z
    return out, {"rotated_deg": round(float(np.degrees(-off)), 1)}


def body_size(pos):
    """척추(골반 중심→어깨 중심) + 허벅지 + 정강이 (좌우 평균), 프레임 중앙값"""
    spine = np.linalg.norm(mid(pos, L_SH, R_SH) - mid(pos, L_HIP, R_HIP), axis=1)
    thigh = (np.linalg.norm(pos[:, 25] - pos[:, 23], axis=1) + np.linalg.norm(pos[:, 26] - pos[:, 24], axis=1)) / 2
    shin = (np.linalg.norm(pos[:, 27] - pos[:, 25], axis=1) + np.linalg.norm(pos[:, 28] - pos[:, 26], axis=1)) / 2
    return float(np.median(spine + thigh + shin))


def s10_scale(pos):
    """P11 체격 정규화: 척추+다리 길이가 REF_BODY가 되도록 원점(바닥 위 골반 아래) 기준 균일 배율"""
    size = body_size(pos)
    k = REF_BODY / size
    return pos * k, {"body_size_m": round(size, 4), "scale": round(k, 4)}


# ---------------------------------------------------------------
def run_pipeline(path):
    name = os.path.splitext(os.path.basename(path))[0]
    pos_nan, vis = load_npz_full(path)
    stages, log = {}, {}

    stages["S0_raw"] = pp.load_raw_keypoints(path).astype(np.float64)
    stages["S1_timeline"], log["S1_timeline"] = s1_restore_timeline(pos_nan)
    stages["S2_fps"], pos_nan, vis, log["S2_fps"] = s2_resample_fps(
        stages["S1_timeline"], pos_nan, vis, video_fps(name))
    _, stages["S3_lr_swap"], log["S3_lr_swap"] = s3_fix_lr_swap(pos_nan)
    stages["S4_visibility"], log["S4_visibility"] = s4_visibility(stages["S3_lr_swap"], vis)
    stages["S5_despike"], log["S5_despike"] = s5_despike(stages["S4_visibility"])
    stages["S6_smooth"], log["S6_smooth"] = s6_smooth(stages["S5_despike"])
    stages["S7_bone"], log["S7_bone"] = s7_fix_bones(stages["S6_smooth"])
    stages["S8_ground"], log["S8_ground"] = s8_ground(stages["S7_bone"])
    stages["S9_facing"], log["S9_facing"] = s9_facing(stages["S8_ground"])
    stages["S10_scale"], log["S10_scale"] = s10_scale(stages["S9_facing"])
    return stages, log, vis


def main():
    paths = sorted(glob(f"{RAW_KEYPOINTS_DIR}/*.npz"))
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        out_dir = os.path.join(PIPELINE_DIR, name)
        os.makedirs(out_dir, exist_ok=True)

        stages, log, _ = run_pipeline(path)
        for st, seq in stages.items():
            np.save(os.path.join(out_dir, f"{st}.npy"), seq.astype(np.float32))

        provided = pp.create_height_corrected_target(stages["S0_raw"].astype(np.float32))
        np.save(os.path.join(PROCESSED_DIR, f"{name}_provided.npy"), provided)

        final = stages["S10_scale"].astype(np.float32)
        np.save(os.path.join(PROCESSED_DIR, f"{name}_final.npy"), final)
        pp.export_unity_csv(final, os.path.join(PROCESSED_DIR, f"{name}_final.csv"))

        # Unity 비교 재생용 CSV (같은 시간축·30fps)
        raw30 = stages["S2_fps"].astype(np.float32)
        for tag, seq in [("raw", raw30),
                         ("provided", pp.create_height_corrected_target(raw30)),
                         ("final", final)]:
            pp.export_unity_csv(seq, os.path.join(UNITY_DIR, f"{name}_{tag}.csv"))

        with open(os.path.join(out_dir, "log.json"), "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2, ensure_ascii=False)

        print(f"\n[{name}]")
        for k, v in log.items():
            print(f"  {k}: {v if k != 'S7_bone' else '(bone lengths saved)'}")


if __name__ == "__main__":
    main()
