# -*- coding: utf-8 -*-
"""
NBA Live 얼굴 텍스처 눈·코·입 자동 측정 도구 REV2
기존 NBA06_얼굴_눈코입_자동측정.py 의 화면 구성과 사용법을 유지하고,
저해상도 얼굴 텍스처에서 '측정'과 '추정'을 구분해 신뢰도와 함께 기록하도록 고친 버전.

필요 패키지: pillow, opencv-python, numpy (기존과 동일, 추가 설치 없음)

GUI 실행:  python NBA06_얼굴_눈코입_자동측정_REV2.py
명령줄:    python NBA06_얼굴_눈코입_자동측정_REV2.py --cli 이미지폴더 [--out 결과폴더] [--min-conf 0.5] [--overlay]
"""
import os
import sys
import csv
import math
import argparse

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    HAVE_TK = True
except Exception:          # tkinter 가 없는 환경에서도 --cli 는 동작
    tk = ttk = filedialog = messagebox = None
    HAVE_TK = False
from PIL import Image, ImageDraw
try:
    from PIL import ImageTk
except Exception:          # tkinter 가 없으면 ImageTk 도 못 씀 (--cli 에는 불필요)
    ImageTk = None
import cv2
import numpy as np

APP_TITLE = "NBA Live 얼굴 텍스처 자동측정 도구 REV2"
IMAGE_EXTS = (".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff")

# ----- 분석 설정 -----
ANALYSIS_SIZE = 512          # 분석 전 이 크기(짧은 변 기준)까지 확대. 이미 크면 그대로
DEFAULT_MIN_CONF = 0.50      # 이 값 이상이어야 '측정'으로 인정하고 통계에 포함
MEASURE_CONF = {"eyes": 0.78, "mouth": 0.50, "nose": 0.50}   # 항목별 '측정' 인정 기준 (눈은 오검출 방지를 위해 더 엄격)
FAIL_CONF = 0.15             # 전체 신뢰도가 이 값 미만이면 '실패'로 분류
# 비율 기반 추정에 쓰는 기본 위치 (이미지 크기 대비). 04 얼굴 텍스처 167장에서 측정 성공한 값의 중앙값 근처
PRIOR_EYE_Y = 0.37
EYE_Y_TOLERANCE = 0.08       # 눈 높이가 기본 위치(이미지 높이 대비)에서 이만큼 넘게 벗어나면 측정으로 인정하지 않음
PRIOR_EYE_HALF = 0.14        # 눈 사이 거리의 절반 (이미지 너비 대비)
PRIOR_MOUTH_FROM_EYE = 0.85  # 눈~입 거리 / 눈 사이 거리
PRIOR_NOSE_FRAC = 0.55       # 눈~입 사이에서 코의 위치 비율

SRC_MEASURED = "측정"
SRC_ASSISTED = "보조추정"      # 눈 위치를 기준으로 범위를 좁혀 측정했으나 신뢰도가 낮음
SRC_ESTIMATED = "비율추정"


def load_cascade(filename):
    """Haar 파일이 있으면 읽고, 없으면 None (REV2는 Haar 없이도 동작)."""
    try:
        path = os.path.join(cv2.data.haarcascades, filename)
        if not os.path.exists(path):
            return None
        cascade = cv2.CascadeClassifier(path)
        return None if cascade.empty() else cascade
    except Exception:
        return None


def center(box):
    x, y, w, h = box
    return (x + w / 2.0, y + h / 2.0)


def read_image_rgb(path):
    """한글 경로 안전: np.fromfile + Pillow 로만 읽는다 (cv2.imread 사용 안 함)."""
    with open(path, "rb") as f:
        data = f.read()
    import io
    pil = Image.open(io.BytesIO(data)).convert("RGB")
    rgb = np.asarray(pil).copy()
    if rgb.size == 0:
        raise ValueError("이미지 데이터가 비어 있습니다.")
    return rgb


def preprocess(rgb):
    """저해상도 대응: 확대 보간 → 노이즈 제거 → 명암(CLAHE) 보정. (확대배율, 보정 RGB, L채널, a채널) 반환"""
    h, w = rgb.shape[:2]
    scale = max(1.0, ANALYSIS_SIZE / float(min(h, w)))
    scale = min(scale, 8.0)
    if scale > 1.0:
        big = cv2.resize(rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC)
    else:
        big = rgb
    big = cv2.fastNlMeansDenoisingColored(big, None, 3, 3, 5, 15)
    lab = cv2.cvtColor(big, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return scale, big, lab[:, :, 0].astype(np.float32), lab[:, :, 1].astype(np.float32)


def _eye_response(L, W):
    """눈 같은 점: 주변보다 어둡고 좌우 양쪽이 더 밝음(흰자위/피부). 머리카락 가장자리처럼 한쪽만 어두운 것은 약함."""
    gs = cv2.GaussianBlur(L, (0, 0), 0.007 * W)
    dx = max(2, int(0.028 * W))
    flank = np.minimum(np.roll(gs, dx, 1), np.roll(gs, -dx, 1)) - gs
    dark = np.maximum(cv2.GaussianBlur(L, (0, 0), 0.035 * W) - gs, 0)
    return np.maximum(flank, 0) * np.sqrt(dark)


def find_eyes(L, W, H):
    """좌우 대칭 쌍 탐색. (점수, 중심x, 반거리, y, 왼쪽반응, 오른쪽반응, 2위점수, 아래행 후보) 반환"""
    B = _eye_response(L, W)
    ys = np.arange(int(0.22 * H), int(0.52 * H), 2)
    cands = []
    for cx in np.arange(0.45 * W, 0.55 * W, 3):
        for d in np.arange(0.08 * W, 0.16 * W, 2):
            xl, xr = int(cx - d), int(cx + d)
            l, r = B[ys, xl], B[ys, xr]
            prior = np.exp(-(((ys / float(H)) - PRIOR_EYE_Y) / 0.09) ** 2 / 2)
            lm, rm = np.maximum(l, 0), np.maximum(r, 0)
            bal = (np.minimum(lm, rm) / (np.maximum(lm, rm) + 1e-6)) ** 0.5     # 한쪽만 강한 후보(머리카락 가장자리 등) 감점
            sc = np.sqrt(lm * rm) * prior * bal
            k = int(np.argmax(sc))
            cands.append((float(sc[k]), float(cx), float(d), float(ys[k]), float(l[k]), float(r[k])))
    cands.sort(reverse=True)
    best = cands[0]
    # 눈썹과 눈이 둘 다 강하면 아래쪽(눈) 우선
    for c in cands:
        dy = c[3] - best[3]
        if 0.025 * H <= dy <= 0.10 * H and c[0] >= 0.35 * best[0]:
            best = c
            break
    second = max([c[0] for c in cands if abs(c[3] - best[3]) > 0.06 * H] + [0.0])
    return best, second


def mirror_ncc(L, W, H, cx, d, ey):
    """왼쪽 눈 주변 조각과 (좌우 반전한) 오른쪽 눈 주변 조각의 상관. 둘 다 진짜 눈이면 높고, 한쪽이 머리카락·귀 등이면 낮다."""
    hw, hh = int(0.06 * W), int(0.035 * H)
    def patch(x):
        x0, y0 = int(round(x)) - hw, int(round(ey)) - hh
        if x0 < 0 or y0 < 0 or x0 + 2 * hw > W or y0 + 2 * hh > H:
            return None
        return L[y0:y0 + 2 * hh, x0:x0 + 2 * hw]
    a, b = patch(cx - d), patch(cx + d)
    if a is None or b is None:
        return 0.0
    b = b[:, ::-1]
    a = a - a.mean(); b = b - b.mean()
    den = math.sqrt(float((a * a).sum() * (b * b).sum())) + 1e-6
    return float((a * b).sum() / den)


def find_mouth(L, A, W, H, cx, ey, ed):
    """눈 위치로 범위를 좁혀 입(가로 어두운/붉은 선)을 찾는다. (y, 신뢰도 재료)"""
    y0, y1 = int(ey + 0.50 * ed), int(min(H - 2, ey + 1.30 * ed))
    xa, xb = int(cx - 0.32 * ed), int(cx + 0.32 * ed)
    if y1 - y0 < 8 or xb - xa < 8:
        return None
    band_l = L[y0:y1, xa:xb]
    band_a = A[y0:y1, xa:xb]
    # 줄별 평균: 어두운 줄 + 붉은 줄이 입술선
    row_dark = -cv2.GaussianBlur(band_l.mean(axis=1, keepdims=True), (0, 0), 1.5)[:, 0]
    row_red = cv2.GaussianBlur(band_a.mean(axis=1, keepdims=True), (0, 0), 1.5)[:, 0]
    def norm(v):
        v = v - np.median(v)
        s = np.median(np.abs(v)) * 1.4826 + 1e-6
        return v / s
    prof = norm(row_dark) + 0.7 * norm(row_red)
    # 주변 대비(국소 돌출) 로 강조: 위아래 ±0.12*ed 평균을 뺌
    k = max(2, int(0.12 * ed))
    ker = np.ones(2 * k + 1, dtype=np.float32) / (2 * k + 1)
    local = prof - np.convolve(prof, ker, mode="same")
    i = int(np.argmax(local))
    peak = float(local[i])
    rest = np.delete(local, range(max(0, i - k), min(len(local), i + k + 1)))
    second = float(np.max(rest)) if rest.size else 0.0
    return y0 + i, peak, second


def find_nose(L, W, H, cx, ey, my, ed):
    """코끝/콧구멍 그림자: 눈~입 사이 중앙선의 가장 어두운 작은 점. 약하면 None."""
    y0, y1 = int(ey + 0.20 * (my - ey)), int(my - 0.18 * (my - ey))
    xa, xb = int(cx - 0.22 * ed), int(cx + 0.22 * ed)
    if y1 - y0 < 6 or xb - xa < 6:
        return None
    band = L[y0:y1, xa:xb]
    row = -cv2.GaussianBlur(band.mean(axis=1, keepdims=True), (0, 0), 1.2)[:, 0]
    ref = np.median(row)
    sd = np.median(np.abs(row - ref)) * 1.4826 + 1e-6
    i = int(np.argmax(row))
    z = (row[i] - ref) / sd
    return y0 + i, float(z)


def _clip01(v):
    return float(max(0.0, min(1.0, v)))


def detect_features(image_path, face_cascade=None, eye_cascade=None, nose_cascade=None, mouth_cascade=None):
    """기존 detect_features 와 같은 이름·키를 유지하고, REV2 항목(출처·신뢰도)을 추가해 반환."""
    rgb = read_image_rgb(image_path)
    h0, w0 = rgb.shape[:2]
    base = {"file": os.path.basename(image_path), "width": w0, "height": h0,
            "status": "실패", "face": None, "eyes": None, "nose": None, "mouth": None,
            "src": {"eyes": "", "nose": "", "mouth": ""}, "conf": {"eyes": 0.0, "nose": 0.0, "mouth": 0.0},
            "overall": 0.0, "analysis_scale": 1.0, "note": ""}
    if min(h0, w0) < 24:
        base["note"] = "이미지가 너무 작음(24px 미만)"
        return base
    if float(np.asarray(Image.fromarray(rgb).convert("L")).std()) < 6.0:
        base["note"] = "대비가 거의 없는 이미지(단색에 가까움)"
        return base
    scale, big, L, A = preprocess(rgb)
    H, W = L.shape[:2]

    # --- 눈 ---
    (esc, cx, d, ey, el, er), esc2 = find_eyes(L, W, H)
    sym = min(el, er) / (max(el, er) + 1e-6)
    ncc = mirror_ncc(L, W, H, cx, d, ey)
    sharp = 1.0 - (esc2 / esc) if esc > 0 else 0.0
    eye_conf = _clip01(0.30 * _clip01(esc / 150.0) + 0.20 * _clip01(sharp * 1.5) + 0.20 * _clip01(sym * 1.2) + 0.30 * _clip01(ncc))
    note = []
    # Haar 교차 확인 (파일이 있을 때만): 눈 한 쌍이 우리 결과와 비슷하면 신뢰도 보강, 크게 다르면 표시
    if eye_cascade is not None:
        try:
            g8 = np.clip(L, 0, 255).astype(np.uint8)
            boxes = eye_cascade.detectMultiScale(g8, 1.08, 4, minSize=(max(8, W // 20), max(6, H // 30)))
            cs = [center(b) for b in boxes if 0.2 * H < center(b)[1] < 0.55 * H]
            hit = sum(1 for p in cs if (abs(p[0] - (cx - d)) < 0.05 * W or abs(p[0] - (cx + d)) < 0.05 * W) and abs(p[1] - ey) < 0.05 * H)
            if hit >= 2:
                eye_conf = min(1.0, eye_conf + 0.15); note.append("눈 Haar 일치")
            elif cs and hit == 0:
                eye_conf = max(0.0, eye_conf - 0.10); note.append("눈 Haar 불일치")
        except Exception:
            pass
    # 위치 점검: 눈 높이가 기본 위치(PRIOR_EYE_Y)에서 크게 벗어나면 '측정'으로 인정하지 않고 확인 대상으로 둔다.
    # (얼굴이 아래로 밀린 이미지에서 머리선·이마를 눈으로 잘못 잡아도 정상 측정처럼 보이는 것을 막기 위함)
    if abs(ey / float(H) - PRIOR_EYE_Y) > EYE_Y_TOLERANCE:
        eye_conf = min(eye_conf, 0.60)
        note.append("눈 높이가 기본 위치에서 벗어남(확인 필요)")
    if eye_conf >= MEASURE_CONF["eyes"]:
        eye_src = SRC_MEASURED
    else:
        eye_src = SRC_ESTIMATED if eye_conf < 0.30 else SRC_ASSISTED
    if eye_conf < 0.30:
        # 검출이 불확실 → 비율 기반 기본 위치
        cx, d, ey = 0.5 * W, PRIOR_EYE_HALF * W, PRIOR_EYE_Y * H
    ed = 2.0 * d

    # --- 입 ---
    m = find_mouth(L, A, W, H, cx, ey, ed)
    if m is not None:
        my, mpk, msec = m
        mouth_conf = _clip01(0.55 * _clip01(mpk / 4.0) + 0.45 * _clip01(1.0 - max(msec, 0) / max(mpk, 1e-6)))
        if eye_src != SRC_MEASURED:        # 기준 눈이 불확실하면 입 신뢰도도 제한
            mouth_conf = min(mouth_conf, 0.45)
    else:
        mpk = 0.0; mouth_conf = 0.0; my = ey + PRIOR_MOUTH_FROM_EYE * ed
    if mouth_conf >= MEASURE_CONF["mouth"]:
        mouth_src = SRC_MEASURED
    elif mouth_conf >= 0.30:
        mouth_src = SRC_ASSISTED
    else:
        mouth_src = SRC_ESTIMATED
        my = ey + PRIOR_MOUTH_FROM_EYE * ed
    mx = cx

    # --- 코 ---
    n = find_nose(L, W, H, cx, ey, my, ed)
    nose_default = ey + PRIOR_NOSE_FRAC * (my - ey)
    if n is not None and mouth_src != SRC_ESTIMATED and eye_src == SRC_MEASURED:
        ny, nz = n
        nose_conf = _clip01(nz / 6.0)
        # 코는 윤곽이 약해 오검출이 잦다: 비율 위치에서 너무 멀면 버린다
        if abs(ny - nose_default) > 0.22 * (my - ey):
            nose_conf = min(nose_conf, 0.25)
    else:
        ny, nose_conf = nose_default, 0.0
    if nose_conf >= MEASURE_CONF["nose"]:
        nose_src = SRC_MEASURED
    elif nose_conf >= 0.30:
        nose_src = SRC_ASSISTED
    else:
        nose_src = SRC_ESTIMATED
        ny = nose_default
    nx = cx

    # --- 얼굴 영역: Haar 얼굴 상자가 있고 눈 위치와 맞으면 사용, 아니면 눈 기준 비율로 계산 ---
    # (눈에서 얼굴 상자를 만들면 눈 좌표가 항상 같은 값이 되어 통계가 무의미해지므로, 눈과 독립인 '이미지 전체'를 기준으로 삼는다.
    #  04 얼굴 텍스처는 이미지 한 장이 얼굴 한 개 전개도라서 이미지 전체 기준 좌표가 곧 얼굴 기준 좌표다.)
    face = (0.0, 0.0, float(W), float(H))
    face_src = "이미지 전체"
    if face_cascade is not None:
        try:
            g8 = np.clip(L, 0, 255).astype(np.uint8)
            faces = face_cascade.detectMultiScale(g8, 1.1, 4, minSize=(max(40, W // 10), max(40, H // 10)))
            ok = [f for f in faces if abs(f[0] + f[2] / 2.0 - cx) < 0.12 * W and 0.30 * W < f[2] < 0.75 * W and f[1] < ey < f[1] + f[3]]
            if ok:
                face = tuple(float(v) for v in max(ok, key=lambda b: b[2] * b[3])); face_src = "Haar"
        except Exception:
            pass

    # 분석 좌표 → 원본 픽셀 좌표 ((x+0.5)/s-0.5 로 화소 중심 보정)
    def back(x, y):
        return ((x + 0.5) / scale - 0.5, (y + 0.5) / scale - 0.5)
    le, re = back(cx - d, ey), back(cx + d, ey)
    nose_p, mouth_p = back(nx, ny), back(mx, my)
    if face_src == "이미지 전체":
        fx, fy, fw0, fh0 = 0.0, 0.0, float(w0), float(h0)
    else:
        fx, fy = back(face[0], face[1]); fw0, fh0 = face[2] / scale, face[3] / scale

    overall = _clip01(0.45 * eye_conf + 0.35 * mouth_conf + 0.20 * nose_conf)
    meas = [s for s in (eye_src, mouth_src, nose_src)]
    if overall < FAIL_CONF and eye_src == SRC_ESTIMATED and mouth_src == SRC_ESTIMATED:
        status = "실패"
    elif eye_src == SRC_MEASURED and mouth_src == SRC_MEASURED and nose_src == SRC_MEASURED:
        status = "측정 성공"
    elif eye_src == SRC_MEASURED and mouth_src == SRC_MEASURED:
        status = "측정 성공(코 추정)"
    elif eye_src == SRC_ESTIMATED and mouth_src == SRC_ESTIMATED:
        status = "전체 추정"
    else:
        status = "일부 추정"
    base.update({
        "status": status, "face": (fx, fy, fw0, fh0), "face_src": face_src,
        "eyes": (le, re), "nose": nose_p, "mouth": mouth_p,
        "src": {"eyes": eye_src, "nose": nose_src, "mouth": mouth_src},
        "conf": {"eyes": round(eye_conf, 3), "nose": round(nose_conf, 3), "mouth": round(mouth_conf, 3)},
        "overall": round(overall, 3), "analysis_scale": round(scale, 3), "note": " / ".join(note)})
    return base


def normalized_points(r, only_measured=True, min_conf=DEFAULT_MIN_CONF):
    """얼굴 영역 기준 0~1 좌표와 이미지 전체 기준 0~1 좌표. only_measured 면 '측정'이고 신뢰도 이상인 항목만."""
    if not r.get("face"):
        return {}
    fx, fy, fw, fh = r["face"]
    W, H = float(r["width"]), float(r["height"])
    out = {}

    def ok(key):
        if not only_measured:
            return True
        return r["src"].get(key) == SRC_MEASURED and r["conf"].get(key, 0) >= min_conf
    if r.get("eyes") and ok("eyes"):
        (lx, ly), (rx, ry) = r["eyes"]
        out["left_eye_x"] = (lx - fx) / fw; out["left_eye_y"] = (ly - fy) / fh
        out["right_eye_x"] = (rx - fx) / fw; out["right_eye_y"] = (ry - fy) / fh
        out["eye_distance"] = (rx - lx) / fw
        out["img_left_eye_x"] = lx / W; out["img_left_eye_y"] = ly / H
        out["img_right_eye_x"] = rx / W; out["img_right_eye_y"] = ry / H
    for key in ("nose", "mouth"):
        p = r.get(key)
        if p and ok(key):
            out[key + "_x"] = (p[0] - fx) / fw; out[key + "_y"] = (p[1] - fy) / fh
            out["img_" + key + "_x"] = p[0] / W; out["img_" + key + "_y"] = p[1] / H
    return out


def analyze_folder(folder, files=None, min_conf=DEFAULT_MIN_CONF, cascades=(None, None, None, None)):
    if files is None:
        files = [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(IMAGE_EXTS)]
    results = []
    for path in files:
        try:
            results.append(detect_features(path, *cascades))
        except Exception as exc:
            results.append({"file": os.path.basename(path), "width": 0, "height": 0, "status": "실패(오류)",
                            "face": None, "eyes": None, "nose": None, "mouth": None,
                            "src": {"eyes": "", "nose": "", "mouth": ""}, "conf": {"eyes": 0, "nose": 0, "mouth": 0},
                            "overall": 0.0, "analysis_scale": 1.0, "note": str(exc)})
    return results


CSV_COLUMNS = ["file", "status", "overall_conf", "width", "height", "analysis_scale", "face_x", "face_y", "face_width", "face_height",
               "left_eye_x", "left_eye_y", "right_eye_x", "right_eye_y", "eye_distance", "nose_x", "nose_y", "mouth_x", "mouth_y",
               "eyes_source", "eyes_conf", "nose_source", "nose_conf", "mouth_source", "mouth_conf",
               "use_in_stats", "img_left_eye_x", "img_left_eye_y", "img_right_eye_x", "img_right_eye_y",
               "img_nose_x", "img_nose_y", "img_mouth_x", "img_mouth_y", "note"]


def csv_row(r, min_conf=DEFAULT_MIN_CONF):
    """CSV 한 줄. 얼굴 기준 좌표는 추정치도 모두 기록하되 출처·신뢰도 열로 구분하고, use_in_stats 로 통계 포함 여부를 표시."""
    row = {"file": r["file"], "status": r["status"], "overall_conf": r.get("overall", ""), "width": r["width"], "height": r["height"],
           "analysis_scale": r.get("analysis_scale", ""), "note": r.get("note", "")}
    for k in ("eyes", "nose", "mouth"):
        row[k + "_source"] = r["src"].get(k, ""); row[k + "_conf"] = r["conf"].get(k, "")
    if r.get("face"):
        fx, fy, fw, fh = r["face"]
        row.update(face_x=round(fx, 2), face_y=round(fy, 2), face_width=round(fw, 2), face_height=round(fh, 2))
        allp = normalized_points(r, only_measured=False)
        row.update({k: round(v, 4) for k, v in allp.items()})
        meas = normalized_points(r, only_measured=True, min_conf=min_conf)
        row["use_in_stats"] = ",".join(k for k, lab in (("eyes", "eyes"), ("nose", "nose"), ("mouth", "mouth"))
                                       if (k == "eyes" and "left_eye_x" in meas) or (k != "eyes" and k + "_x" in meas))
    return row


def write_csv(path, results, min_conf=DEFAULT_MIN_CONF):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in results:
            w.writerow(csv_row(r, min_conf))


def write_fail_list(path, results):
    fails = [r for r in results if r["status"].startswith("실패")]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "status", "overall_conf", "note"])
        for r in fails:
            w.writerow([r["file"], r["status"], r.get("overall", ""), r.get("note", "")])
    return len(fails)


def summary_text(results, min_conf=DEFAULT_MIN_CONF, include_estimates=False):
    n = len(results)
    cnt = {}
    for r in results:
        cnt[r["status"]] = cnt.get(r["status"], 0) + 1
    lines = [f"전체 이미지: {n}장"] + [f"  {k}: {v}장" for k, v in sorted(cnt.items(), key=lambda x: -x[1])]
    keys = {}
    used = {"eyes": 0, "nose": 0, "mouth": 0}
    excluded = {"eyes": 0, "nose": 0, "mouth": 0}
    for r in results:
        if not r.get("face"):
            continue
        pts = normalized_points(r, only_measured=not include_estimates, min_conf=min_conf)
        for k, v in pts.items():
            if not k.startswith("img_"):
                keys.setdefault(k, []).append(v)
        for g, flag in (("eyes", "left_eye_x"), ("nose", "nose_x"), ("mouth", "mouth_x")):
            if flag in pts:
                used[g] += 1
            else:
                excluded[g] += 1
    labels = {"left_eye_x": "왼쪽 눈 X", "left_eye_y": "왼쪽 눈 Y", "right_eye_x": "오른쪽 눈 X", "right_eye_y": "오른쪽 눈 Y",
              "eye_distance": "눈 사이 거리", "nose_x": "코 X", "nose_y": "코 Y", "mouth_x": "입 X", "mouth_y": "입 Y"}
    lines.append("")
    lines.append(f"통계 기준: {'추정 포함' if include_estimates else '측정만'} / 신뢰도 {min_conf:.2f} 이상")
    lines.append(f"통계에 사용: 눈 {used['eyes']}장, 코 {used['nose']}장, 입 {used['mouth']}장")
    lines.append(f"통계에서 제외(추정·저신뢰): 눈 {excluded['eyes']}장, 코 {excluded['nose']}장, 입 {excluded['mouth']}장")
    lines.append("얼굴 영역 기준 평균 위치 (0~1)")
    for k, lab in labels.items():
        vals = keys.get(k)
        if vals:
            a = np.asarray(vals)
            lines.append(f"{lab}: {a.mean():.3f} ± {a.std():.3f} ({len(vals)}개)")
    if not include_estimates:
        lines.append("※ 코는 윤곽이 약해 대부분 비율 추정이라 통계에서 빠질 수 있음")
    return "\n".join(lines)


def draw_overlay(path, r, size=None):
    im = Image.fromarray(read_image_rgb(path))
    draw = ImageDraw.Draw(im)
    colors = {SRC_MEASURED: {"eyes": "lime", "nose": "yellow", "mouth": "red"}}
    if r["face"]:
        x, y, w, h = r["face"]
        draw.rectangle((x, y, x + w, y + h), outline="cyan", width=1)
    rad = max(3, min(im.size) // 70)
    for key in ("eyes", "nose", "mouth"):
        val = r.get(key)
        if not val:
            continue
        measured = r["src"].get(key) == SRC_MEASURED
        col = colors[SRC_MEASURED][key] if measured else "gray"
        pts = val if key == "eyes" else [val]
        for p in pts:
            x, y = p
            if measured:
                draw.ellipse((x - rad, y - rad, x + rad, y + rad), outline=col, width=2)
            else:   # 추정은 점선 느낌의 X 표시
                draw.line((x - rad, y - rad, x + rad, y + rad), fill=col, width=2)
                draw.line((x - rad, y + rad, x + rad, y - rad), fill=col, width=2)
    if size:
        im.thumbnail(size)
    return im


class FaceMeasureApp:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1060x720")
        self.results = []
        self.current_dir = ""
        self.preview_photo = None
        self.cascades = (
            load_cascade("haarcascade_frontalface_default.xml"),
            load_cascade("haarcascade_eye_tree_eyeglasses.xml"),
            load_cascade("haarcascade_mcs_nose.xml"),
            load_cascade("haarcascade_smile.xml"),
        )
        self.min_conf = tk.DoubleVar(value=DEFAULT_MIN_CONF)
        self.include_est = tk.BooleanVar(value=False)
        self.build_ui()

    def build_ui(self):
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill="x")
        ttk.Button(top, text="얼굴 이미지 폴더 선택", command=self.choose_folder).pack(side="left")
        ttk.Button(top, text="측정 시작", command=self.run_measure).pack(side="left", padx=6)
        ttk.Button(top, text="CSV 저장", command=self.save_csv).pack(side="left")
        ttk.Button(top, text="실패 목록 저장", command=self.save_fail_list).pack(side="left", padx=6)
        ttk.Button(top, text="평균 얼굴 이미지 저장", command=self.save_average).pack(side="left")
        self.folder_label = ttk.Label(top, text="폴더를 선택해줘")
        self.folder_label.pack(side="left", padx=12)
        opt = ttk.Frame(self.root, padding=(10, 0))
        opt.pack(fill="x")
        ttk.Label(opt, text="통계에 넣을 최소 신뢰도").pack(side="left")
        ttk.Spinbox(opt, from_=0.0, to=1.0, increment=0.05, width=5, textvariable=self.min_conf,
                    command=self.update_summary).pack(side="left", padx=4)
        ttk.Checkbutton(opt, text="추정값도 통계에 포함", variable=self.include_est,
                        command=self.update_summary).pack(side="left", padx=10)
        body = ttk.Panedwindow(self.root, orient="horizontal")
        body.pack(fill="both", expand=True, padx=10, pady=(6, 10))
        left = ttk.Frame(body)
        right = ttk.Frame(body)
        body.add(left, weight=1)
        body.add(right, weight=2)
        ttk.Label(left, text="측정 파일 목록").pack(anchor="w")
        self.tree = ttk.Treeview(left, columns=("status", "conf"), show="tree headings", height=25)
        self.tree.heading("#0", text="파일명")
        self.tree.heading("status", text="결과")
        self.tree.heading("conf", text="신뢰도")
        self.tree.column("#0", width=190)
        self.tree.column("status", width=120)
        self.tree.column("conf", width=60)
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self.show_selected)
        ttk.Label(right, text="선택 이미지 / 인식 위치 (○ 측정, ✕ 추정)").pack(anchor="w")
        self.preview = tk.Canvas(right, bg="#242424", highlightthickness=0)
        self.preview.pack(fill="both", expand=True)
        self.summary = tk.Text(right, height=13, wrap="word")
        self.summary.pack(fill="x", pady=(8, 0))
        self.set_text("측정 결과가 여기에 표시돼.\n※ ○는 측정, ✕(회색)는 비율·보조 추정이야. 추정값은 기본적으로 통계에서 빠져.")

    def set_text(self, msg):
        self.summary.configure(state="normal")
        self.summary.delete("1.0", "end")
        self.summary.insert("end", msg)
        self.summary.configure(state="disabled")

    def choose_folder(self):
        path = filedialog.askdirectory(title="얼굴 텍스처 폴더 선택")
        if path:
            self.current_dir = path
            self.folder_label.config(text=path)
            self.results.clear()
            for item in self.tree.get_children():
                self.tree.delete(item)
            self.preview.delete("all")

    def run_measure(self):
        if not self.current_dir:
            messagebox.showinfo(APP_TITLE, "먼저 얼굴 이미지 폴더를 선택해줘.")
            return
        files = [os.path.join(self.current_dir, f) for f in sorted(os.listdir(self.current_dir))
                 if f.lower().endswith(IMAGE_EXTS)]
        if not files:
            messagebox.showwarning(APP_TITLE, "선택한 폴더에 이미지가 없어.")
            return
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.results = []
        for i, path in enumerate(files):
            r = analyze_folder(self.current_dir, [path], cascades=self.cascades)[0]
            self.results.append(r)
            self.tree.insert("", "end", iid=str(len(self.results) - 1), text=r["file"],
                             values=(r["status"], f"{r.get('overall', 0):.2f}"))
            if i % 10 == 0:
                self.root.update_idletasks()
        self.update_summary()
        if self.results:
            self.tree.selection_set("0")
            self.show_selected()

    def show_selected(self, event=None):
        sel = self.tree.selection()
        if not sel:
            return
        result = self.results[int(sel[0])]
        path = os.path.join(self.current_dir, result["file"])
        im = draw_overlay(path, result, (640, 460))
        self.preview_photo = ImageTk.PhotoImage(im)
        self.preview.delete("all")
        self.preview.create_image(10, 10, anchor="nw", image=self.preview_photo)
        lines = [f"파일: {result['file']}", f"상태: {result['status']}  (전체 신뢰도 {result.get('overall', 0):.2f})",
                 f"원본 크기: {result['width']} × {result['height']}  / 분석 확대 {result.get('analysis_scale', 1)}배"]
        if result["face"]:
            fx, fy, fw, fh = result["face"]
            lines.append(f"얼굴 영역({result.get('face_src', '')}): x={fx:.1f}, y={fy:.1f}, 너비={fw:.1f}, 높이={fh:.1f}")
            for key, label in (("eyes", "눈"), ("nose", "코"), ("mouth", "입")):
                p = result.get(key)
                tag = f"[{result['src'][key]} {result['conf'][key]:.2f}]"
                if p:
                    if key == "eyes":
                        lines.append(f"{label} {tag}: 왼쪽({p[0][0]:.1f},{p[0][1]:.1f}) / 오른쪽({p[1][0]:.1f},{p[1][1]:.1f})")
                    else:
                        lines.append(f"{label} {tag}: ({p[0]:.1f},{p[1]:.1f})")
        if result.get("note"):
            lines.append("메모: " + result["note"])
        self.set_text("\n".join(lines))

    def update_summary(self):
        if not self.results:
            return
        try:
            mc = float(self.min_conf.get())
        except Exception:
            mc = DEFAULT_MIN_CONF
        self.set_text(summary_text(self.results, mc, self.include_est.get()))

    def save_csv(self):
        if not self.results:
            messagebox.showinfo(APP_TITLE, "먼저 측정을 실행해줘.")
            return
        path = filedialog.asksaveasfilename(title="측정 결과 CSV 저장", defaultextension=".csv",
                                            initialfile="얼굴_눈코입_측정결과_REV2.csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        write_csv(path, self.results, float(self.min_conf.get()))
        messagebox.showinfo(APP_TITLE, "CSV 저장 완료!\n" + path)

    def save_fail_list(self):
        if not self.results:
            messagebox.showinfo(APP_TITLE, "먼저 측정을 실행해줘.")
            return
        path = filedialog.asksaveasfilename(title="실패 목록 저장", defaultextension=".csv",
                                            initialfile="얼굴_눈코입_실패목록_REV2.csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        n = write_fail_list(path, self.results)
        messagebox.showinfo(APP_TITLE, f"실패 {n}장 목록 저장 완료!\n" + path)

    def save_average(self):
        mc = float(self.min_conf.get())
        valid = [r for r in self.results if r["face"] and normalized_points(r, not self.include_est.get(), mc)]
        if not valid:
            messagebox.showinfo(APP_TITLE, "평균을 계산할 측정 결과가 없어.\n(추정값은 기본으로 제외돼. '추정값도 통계에 포함'을 켜면 사용돼.)")
            return
        path = filedialog.asksaveasfilename(title="평균 위치 이미지 저장", defaultextension=".png",
                                            initialfile="얼굴_평균위치_REV2.png", filetypes=[("PNG", "*.png")])
        if not path:
            return
        canvas = Image.new("RGB", (600, 600), (238, 226, 205))
        d = ImageDraw.Draw(canvas)
        d.ellipse((90, 35, 510, 565), outline=(80, 65, 55), width=3)
        d.line((300, 35, 300, 565), fill=(190, 180, 165), width=1)
        keys = {}
        for r in valid:
            for k, v in normalized_points(r, not self.include_est.get(), mc).items():
                keys.setdefault(k, []).append(v)

        def avg(k):
            return sum(keys[k]) / len(keys[k]) if keys.get(k) else None

        def pt(xk, yk):
            x, y = avg(xk), avg(yk)
            return (int(90 + (x if x is not None else .5) * 420), int(35 + (y if y is not None else .5) * 530))
        for xk, yk in (("left_eye_x", "left_eye_y"), ("right_eye_x", "right_eye_y")):
            if avg(xk) is not None:
                p = pt(xk, yk); d.ellipse((p[0] - 12, p[1] - 7, p[0] + 12, p[1] + 7), fill=(50, 120, 70))
        if avg("nose_x") is not None:
            p = pt("nose_x", "nose_y"); d.ellipse((p[0] - 7, p[1] - 7, p[0] + 7, p[1] + 7), fill=(220, 160, 30))
        if avg("mouth_x") is not None:
            p = pt("mouth_x", "mouth_y"); d.ellipse((p[0] - 15, p[1] - 5, p[0] + 15, p[1] + 5), fill=(180, 60, 60))
        cnt = {g: sum(1 for r in valid if (g + "_x") in normalized_points(r, not self.include_est.get(), mc)) for g in ("nose", "mouth")}
        d.text((15, 575), f"Average landmark guide / N={len(valid)} (mouth {cnt['mouth']}, nose {cnt['nose']})", fill=(30, 30, 30))
        canvas.save(path)
        messagebox.showinfo(APP_TITLE, "평균 위치 이미지 저장 완료!\n" + path)


def run_cli(argv):
    ap = argparse.ArgumentParser(description=APP_TITLE)
    ap.add_argument("--cli", metavar="폴더", required=True, help="이미지 폴더")
    ap.add_argument("--out", default=None, help="결과 저장 폴더 (기본: 이미지 폴더 옆 '측정결과_REV2')")
    ap.add_argument("--min-conf", type=float, default=DEFAULT_MIN_CONF)
    ap.add_argument("--include-estimates", action="store_true")
    ap.add_argument("--overlay", action="store_true", help="이미지별 확인용 오버레이 PNG 저장")
    a = ap.parse_args(argv)
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.cli)), "측정결과_REV2")
    os.makedirs(out, exist_ok=True)
    cascades = (load_cascade("haarcascade_frontalface_default.xml"), load_cascade("haarcascade_eye_tree_eyeglasses.xml"),
                load_cascade("haarcascade_mcs_nose.xml"), load_cascade("haarcascade_smile.xml"))
    print("Haar 파일:", "있음" if cascades[0] else "없음(자체 검출만 사용)")
    results = analyze_folder(a.cli, cascades=cascades)
    write_csv(os.path.join(out, "얼굴_눈코입_측정결과_REV2.csv"), results, a.min_conf)
    nf = write_fail_list(os.path.join(out, "얼굴_눈코입_실패목록_REV2.csv"), results)
    txt = summary_text(results, a.min_conf, a.include_estimates)
    with open(os.path.join(out, "요약_REV2.txt"), "w", encoding="utf-8-sig") as f:
        f.write(txt)
    if a.overlay:
        od = os.path.join(out, "overlay")
        os.makedirs(od, exist_ok=True)
        for r in results:
            if r["width"]:
                draw_overlay(os.path.join(a.cli, r["file"]), r).save(os.path.join(od, os.path.splitext(r["file"])[0] + ".png"))
    print(txt)
    print(f"\n실패 목록 {nf}장 / 저장 위치: {out}")
    return results


if __name__ == "__main__":
    if "--cli" in sys.argv:
        run_cli(sys.argv[1:])
    else:
        if not HAVE_TK:
            print("tkinter 를 사용할 수 없습니다. --cli 모드를 사용하세요.")
            sys.exit(1)
        root = tk.Tk()
        try:
            app = FaceMeasureApp(root)
        except Exception as e:
            messagebox.showerror(APP_TITLE, "프로그램 초기화 실패:\n" + str(e) + "\n\n명령 프롬프트에서 다음을 설치해줘:\npip install pillow opencv-python")
            root.destroy()
            raise
        root.mainloop()
