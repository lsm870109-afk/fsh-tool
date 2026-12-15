# -*- coding: utf-8 -*-
"""
NBA Live 04 얼굴 텍스처 → 06 배치로 옮기기 (시험 버전)
1단계: 04 얼굴을 눈 2점+입 1점으로 06 평균 위치에 맞춰 변환하고, 06 바탕에 부드럽게 합성 (04 원래 피부색 유지,
       06 바탕의 피부(귀·목)는 04 얼굴 피부색으로 옮겨 이음선 제거)
2단계: 합성 결과 전체의 톤을 일괄 조정 (기본: 세트 중앙값 방향으로 약하게, 밝기·채도 이동량 상한 있음)
입력: 04 BMP 폴더(이름_bhed_*.bmp), 06 BMP 폴더(이름_texture0_head_*.bmp), 04 측정 CSV(REV2), 06 평균 위치(기본값 내장)
사용: python NBA04to06_얼굴이식_시험.py --bmp04 폴더 --bmp06 폴더 --csv04 측정결과.csv --out 출력폴더 [--tone-l 0.3 --tone-c 0.3 --max-l 12 --max-c 6]
"""
import os, sys, csv, glob, argparse
import numpy as np, cv2
from PIL import Image

STD06 = dict(le=(0.373, 0.398), re=(0.622, 0.398), mo=(0.496, 0.606), nose=(0.497, 0.535))   # 06 측정 평균 (이미지 크기 대비)
FOREHEAD_Y0, FOREHEAD_Y1 = 0.29, 0.33   # 이 구간에서 06 이마 → 04 얼굴로 전환 (이미지 높이 대비)
STRIP_Y = 0.875      # 이 아래는 눈·입술·이빨 조각 줄이라 색을 건드리지 않음

def load(p, S):
    return np.asarray(Image.open(p).convert("RGB").resize((S, S), Image.LANCZOS)).copy()

def lab(i): return cv2.cvtColor(i, cv2.COLOR_RGB2LAB).astype(np.float32)
def rgb(l): return cv2.cvtColor(np.clip(l, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)

def skin_mask(img, S):
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb); y, cr, cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    m = ((cr > 130) & (cr < 175) & (cb > 75) & (cb < 128) & (y > 45)).astype(np.float32)
    m[int(STRIP_Y * S):, :] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(m, (0, 0), 0.006 * S)

def wmean(l, w):
    w = w[..., None]; return (l * w).sum((0, 1)) / (w.sum() + 1e-6)

EX_DEFAULT = dict(eye_gap=0.0, eye_dy=0.0, eye_k=1.0, eye_ky=None, nose_dy=0.0, mo_dx=0.0, mo_dy=0.0, mo_k=1.0, fore_dy=0.0, mask_w=1.0,
                  eyeL_dx=0.0, eyeL_dy=0.0, eyeL_k=1.0, eyeR_dx=0.0, eyeR_dy=0.0, eyeR_k=1.0, nose_w=0.0, noseL_w=0.0, noseR_w=0.0)
WING_DX, WING_DY = 0.070, 0.0    # 콧볼 위치: 코끝(STD06['nose']) 에서 좌우로 이만큼(이미지 폭 대비), 세로는 코끝과 같은 높이
EX_COLS = {"눈간격": "eye_gap", "눈높이": "eye_dy", "눈크기": "eye_k", "눈세로크기": "eye_ky", "코끝높이": "nose_dy", "입가로": "mo_dx", "입세로": "mo_dy", "입크기": "mo_k", "이마높이": "fore_dy", "얼굴폭": "mask_w",
           "왼눈가로": "eyeL_dx", "왼눈높이": "eyeL_dy", "왼눈크기": "eyeL_k", "오른눈가로": "eyeR_dx", "오른눈높이": "eyeR_dy", "오른눈크기": "eyeR_k",
           "콧볼너비": "nose_w", "왼콧볼": "noseL_w", "오른콧볼": "noseR_w"}

def local_warp(w, S, ex):
    """눈·입 부분만 따로 옮기고 키우는 국소 변형(가우시안 가중). 위치 단위는 256 기준 px, 크기는 배율.
    눈간격 +: 두 눈이 서로 멀어짐 / 눈높이 +: 아래로 / 입세로 +: 아래로 / 입가로 +: 오른쪽"""
    e = dict(EX_DEFAULT); e.update(ex or {}); u = S / 256.0
    kx = e["eye_k"]; ky = kx if e["eye_ky"] is None else e["eye_ky"]
    if all(abs(e[k] - EX_DEFAULT[k]) < 1e-9 for k in ("eye_gap", "eye_dy", "eye_k", "nose_dy", "mo_dx", "mo_dy", "mo_k", "eyeL_dx", "eyeL_dy", "eyeL_k", "eyeR_dx", "eyeR_dy", "eyeR_k", "nose_w", "noseL_w", "noseR_w")) and abs(ky - 1.0) < 1e-9: return w
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32); sx, sy = xx.copy(), yy.copy()
    nx, ny = STD06["nose"]
    feats = [(STD06["le"], ((-e["eye_gap"] / 2 + e["eyeL_dx"]) * u, (e["eye_dy"] + e["eyeL_dy"]) * u), (kx * e["eyeL_k"], ky * e["eyeL_k"]), (.060 * S, .045 * S)),
             (STD06["re"], ((e["eye_gap"] / 2 + e["eyeR_dx"]) * u, (e["eye_dy"] + e["eyeR_dy"]) * u), (kx * e["eyeR_k"], ky * e["eyeR_k"]), (.060 * S, .045 * S)),
             (STD06["nose"], (0.0, e["nose_dy"] * u), (1.0, 1.0), (.050 * S, .028 * S)),
             ((nx - WING_DX, ny + WING_DY), (-(e["nose_w"] + e["noseL_w"]) * u, 0.0), (1.0, 1.0), (.030 * S, .026 * S)),     # 왼쪽 콧볼만 바깥(왼쪽)으로
             ((nx + WING_DX, ny + WING_DY), ((e["nose_w"] + e["noseR_w"]) * u, 0.0), (1.0, 1.0), (.030 * S, .026 * S)),     # 오른쪽 콧볼만 바깥(오른쪽)으로
             (STD06["mo"], (e["mo_dx"] * u, e["mo_dy"] * u), (e["mo_k"], e["mo_k"]), (.100 * S, .055 * S))]
    for (cx, cy), (dx, dy), (k1, k2), (gx, gy) in feats:
        cx, cy = cx * S, cy * S
        g = np.exp(-(((xx - cx) / gx) ** 2 + ((yy - cy) / gy) ** 2) / 2).astype(np.float32)
        z1 = (k1 - 1) * g / (1 + (k1 - 1) * g); z2 = (k2 - 1) * g / (1 + (k2 - 1) * g)
        sx -= (xx - cx) * z1 + dx * g; sy -= (yy - cy) * z2 + dy * g
    return cv2.remap(w, sx, sy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

def face_mask(S, wscale=1.0):
    m = np.zeros((S, S), np.float32)
    cv2.ellipse(m, (int(.5 * S), int(.50 * S)), (int(.27 * S * wscale), int(.31 * S)), 0, 0, 360, 1, -1)
    m = cv2.GaussianBlur(m, (0, 0), 0.035 * S)
    low = np.zeros_like(m); low[int(.66 * S):, :] = 1
    m2 = cv2.GaussianBlur(m, (0, 0), 0.07 * S)           # 턱 쪽은 더 크게 번지게
    return np.clip(np.where(low > 0, np.minimum(m, m2), m), 0, 1)

def pts_from_row(r, S):
    g = lambda k: float(r[k]) * S
    return np.float32([[g("img_left_eye_x"), g("img_left_eye_y")], [g("img_right_eye_x"), g("img_right_eye_y")],
                       [g("img_mouth_x"), g("img_mouth_y")]])

def hair_mask06(base, S):
    """06 바탕에서 머리카락(어둡고 피부색이 아닌 부분)을 잡는다. 이마선은 06 기준으로 쓰기 위함."""
    g = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sk = skin_mask(base, S)
    h = ((g < 70) & (sk < 0.5)).astype(np.float32)
    h[int(.42 * S):, :] = 0                       # 이마 부분(눈높이 위쪽)만 대상
    h = cv2.morphologyEx(h, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(h, (0, 0), 0.004 * S)

def skin_extent(img, S):
    """눈~입 높이(y 0.40~0.62) 줄마다 피부의 좌·우 끝(귀 포함)을 재서 중앙값. 얼굴 좌우 폭과 쏠림을 보는 용도."""
    sm = skin_mask(img, S) > 0.5
    L, R = [], []
    for y in range(int(.40 * S), int(.62 * S)):
        xs = np.where(sm[y])[0]
        if len(xs) > 0.25 * S: L.append(xs[0]); R.append(xs[-1])
    if len(L) < 8: return None
    return float(np.median(L)) / S, float(np.median(R)) / S

def refine_x(w, base06, S, max_shift=0.05, scale_rng=(1.0, 1.0)):
    """윤곽 자동보정: 합성될 04 얼굴(w)의 피부 좌우 끝을 06 바탕의 좌우 끝에 맞추도록 가로 이동·배율을 더한다(상한 있음).
    측정이 불안정하면(끝을 못 잡으면) 아무것도 하지 않는다."""
    e4, e6 = skin_extent(w, S), skin_extent(base06, S)
    if e4 is None or e6 is None: return w, (1.0, 0.0, "윤곽 못 잡음")
    c4, w4 = (e4[0] + e4[1]) / 2, e4[1] - e4[0]; c6, w6 = (e6[0] + e6[1]) / 2, e6[1] - e6[0]
    if w4 < 0.3 or w6 < 0.3: return w, (1.0, 0.0, "윤곽 폭 이상")
    sx = float(np.clip(w6 / w4, *scale_rng)); tx = float(np.clip(c6 - sx * c4, -max_shift, max_shift)) * S
    M = np.float32([[sx, 0, tx + (1 - sx) * 0], [0, 1, 0]])
    return cv2.warpAffine(w, M, (S, S), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT), (sx, tx / S, "보정")

def compose(img4, base06, row, S, detail=0.0, refine=False, fscale=1.0, dx=0.0, dy=0.0, ex=None):
    src = pts_from_row(row, S); dst = np.float32([[STD06[k][0] * S, STD06[k][1] * S] for k in ("le", "re", "mo")])
    M = cv2.getAffineTransform(src, dst)
    w = cv2.warpAffine(img4, M, (S, S), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    if ex: w = local_warp(w, S, ex)
    global LAST_REFINE
    LAST_REFINE = (1.0, 0.0, "꺼짐")
    fx, fy = fscale if isinstance(fscale, (tuple, list)) else (fscale, fscale)
    if fx != 1.0 or fy != 1.0:   # 사람이 정한 얼굴 크기 배율(가로, 세로): 눈·입 사이 중심(0.5, 0.5)을 기준으로
        c = 0.5 * S; Ms = np.float32([[fx, 0, c - fx * c], [0, fy, c - fy * c]])
        w = cv2.warpAffine(w, Ms, (S, S), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    if refine: w, LAST_REFINE = refine_x(w, base06, S)
    if dx or dy:        # 사람이 정한 위치 이동(256 기준 픽셀, +는 오른쪽/아래). 자동 보정 뒤에 더한다
        Mt = np.float32([[1, 0, dx * S / 256], [0, 1, dy * S / 256]])
        w = cv2.warpAffine(w, Mt, (S, S), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    m = face_mask(S, (ex or {}).get('mask_w', 1.0))
    wsk = skin_mask(w, S)
    fmean = wmean(lab(w), wsk * (m > 0.9))
    sm = skin_mask(base06, S); l = lab(base06)
    c = sm.copy(); c[:int(.30 * S)] = 0; c[int(.80 * S):] = 0; c[:, :int(.30 * S)] = 0; c[:, int(.70 * S):] = 0
    mb = wmean(l, c if c.sum() > 50 else sm)
    dab = np.sqrt((l[..., 1] - mb[1]) ** 2 + (l[..., 2] - mb[2]) ** 2)
    sm = sm * np.exp(-(dab ** 2) / (2 * 9.0 ** 2)).astype(np.float32)
    rb = rgb(l + (fmean - mb) * sm[..., None])
    # 이마선은 06 기준: 눈썹 위쪽(이마·머리선)은 06 바탕을 그대로 쓰고(피부색만 04에 맞춤), 눈썹부터 아래만 04 얼굴을 합성한다.
    yy = (np.arange(S, dtype=np.float32) / S)[:, None]
    fy = (ex or {}).get('fore_dy', 0.0) / 256.0
    ramp = np.clip((yy - FOREHEAD_Y0 - fy) / (FOREHEAD_Y1 - FOREHEAD_Y0), 0, 1)
    m2 = m * ramp
    out = (w * m2[..., None] + rb * (1 - m2[..., None])).astype(np.uint8)
    if detail > 0:      # 04 특유의 매끈함을 줄이는 약한 선명도 보정 (얼굴 부분만)
        bl = cv2.GaussianBlur(out, (0, 0), 1.2)
        sharp = np.clip(out.astype(np.float32) + detail * (out.astype(np.float32) - bl), 0, 255)
        out = (sharp * m2[..., None] + out * (1 - m2[..., None])).astype(np.uint8)
    return out, fmean

def tone(img, target, sl, sc, max_l, max_c, S):
    sm = skin_mask(img, S); l = lab(img); cur = wmean(l, sm); d = target - cur
    d = np.array([np.clip(d[0] * sl, -max_l, max_l), np.clip(d[1] * sc, -max_c, max_c), np.clip(d[2] * sc, -max_c, max_c)], np.float32)
    return rgb(l + d * sm[..., None]), d

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detail", type=float, default=0.0, help="얼굴 선명도 보정 세기 (0=없음, 0.6~1.0 권장)")
    ap.add_argument("--bmp04", required=True); ap.add_argument("--bmp06", required=True); ap.add_argument("--csv04", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tone-l", type=float, default=0.3); ap.add_argument("--tone-c", type=float, default=0.3)
    ap.add_argument("--max-l", type=float, default=12.0); ap.add_argument("--max-c", type=float, default=6.0)
    ap.add_argument("--target06", action="store_true", help="톤 목표를 04 세트 중앙값이 아니라 06 얼굴 전체의 중앙 피부색으로 한다")
    ap.add_argument("--refine", action="store_true", help="윤곽(피부 좌우 끝) 기준 가로 위치 자동보정(크기는 건드리지 않음)")
    ap.add_argument("--scale", nargs="*", default=[], help="선수별 얼굴 크기 배율 예: kwjunho=1.06 kichulg=1.08 (1보다 크면 확대)")
    ap.add_argument("--shift", nargs="*", default=[], help="선수별 위치 이동(256 기준 px) 예: kwjunho=-3,2 (오른쪽 +, 아래 +)")
    ap.add_argument("--adjust", default=None, help="보정표 CSV: 이름,크기,가로,세로[,세로크기,눈간격,눈높이,눈크기,입가로,입세로,입크기,이마높이,얼굴폭] (빈 칸은 기본값). 위 옵션보다 우선")
    ap.add_argument("--scale-all", type=float, default=1.0, help="모든 선수에 같은 얼굴 크기 배율")
    ap.add_argument("--only", nargs="*", default=None, help="이 이름들만 처리")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = {r["file"].split("_bhed")[0].lower(): r for r in csv.DictReader(open(a.csv04, encoding="utf-8-sig"))}
    f4 = {os.path.basename(f).split("_bhed")[0].lower(): f for f in glob.glob(os.path.join(a.bmp04, "*.bmp"))}
    f6 = {os.path.basename(f).split("_texture0")[0].lower(): f for f in glob.glob(os.path.join(a.bmp06, "*.bmp"))}
    names = sorted(set(f4) & set(f6) & set(rows))
    if a.only: names = [n for n in names if n in a.only]
    sc = {k.lower(): float(v) for k, v in (t.split('=') for t in a.scale)}
    exs = {}; scy = {}
    sh = {k.lower(): tuple(float(x) for x in v.split(',')) for k, v in (t.split('=') for t in a.shift)}
    if a.adjust:
        for r in csv.DictReader(open(a.adjust, encoding='utf-8-sig')):
            k = (r.get('이름') or '').strip().lower()
            if not k: continue
            if (r.get('크기') or '').strip(): sc[k] = float(r['크기'])
            if (r.get('세로크기') or '').strip(): scy[k] = float(r['세로크기'])
            if (r.get('가로') or '').strip() or (r.get('세로') or '').strip(): sh[k] = (float(r.get('가로') or 0), float(r.get('세로') or 0))
            for col, key in EX_COLS.items():
                if (r.get(col) or '').strip(): exs.setdefault(k, {})[key] = float(r[col])
    res = []
    for n in names:
        S = Image.open(f6[n]).size[0]                                  # 06 바탕 크기에 맞춤
        base = load(f6[n], S); img4 = load(f4[n], S)
        q = "측정" if rows[n]["eyes_source"] == "측정" and rows[n]["mouth_source"] == "측정" else "추정포함"
        out, fm = compose(img4, base, rows[n], S, a.detail, a.refine, (sc.get(n, a.scale_all), scy.get(n, sc.get(n, a.scale_all))), *sh.get(n, (0.0, 0.0)), exs.get(n)); res.append((n, S, base, img4, out, fm, q)); print(f"  {n}: 윤곽보정 배율 {LAST_REFINE[0]:.3f} 이동 {LAST_REFINE[1]:+.3f} ({LAST_REFINE[2]})")
    target = np.median(np.array([r[5] for r in res]), axis=0)
    if a.target06:      # 06 전체 얼굴(이름 대응과 무관하게 06 폴더 전체)의 얼굴 중앙부 피부 평균색의 중앙값
        t6 = []
        for p6 in f6.values():
            im = load(p6, 256); sm = skin_mask(im, 256); c = sm.copy()
            c[:int(.30 * 256)] = 0; c[int(.80 * 256):] = 0; c[:, :int(.30 * 256)] = 0; c[:, int(.70 * 256):] = 0
            if c.sum() > 50: t6.append(wmean(lab(im), c))
        target = np.median(np.array(t6), axis=0); print("06 전체 중앙 피부색 Lab", target.round(1), f"({len(t6)}장)")
    rep = [["name", "size", "04_landmark_quality", "face_L", "face_a", "face_b", "tone_dL", "tone_da", "tone_db"]]
    for n, S, base, img4, out, fm, q in res:
        t, d = tone(out, target, a.tone_l, a.tone_c, a.max_l, a.max_c, S)
        Image.fromarray(t).save(os.path.join(a.out, f"{n}_06배치_톤조정.bmp")); Image.fromarray(out).save(os.path.join(a.out, f"{n}_06배치_원래색.bmp"))
        rep.append([n, S, q] + [f"{v:.1f}" for v in fm] + [f"{v:.1f}" for v in d])
    with open(os.path.join(a.out, "이식_보고.csv"), "w", newline="", encoding="utf-8-sig") as f: csv.writer(f).writerows(rep)
    print("처리", len(res), "쌍 / 일괄 톤 목표 Lab", target.round(1), "/ 04 점 '측정' 쌍", sum(1 for r in res if r[6] == "측정"))
    return res

if __name__ == "__main__":
    main()
