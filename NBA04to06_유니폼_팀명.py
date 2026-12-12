# -*- coding: utf-8 -*-
"""06 유니폼 buni(512x512) 가슴 팀명 교체: 기존 글자(Tsukubu)를 지우고 새 글자를 그린다.
   erase_name(rgb, box) : 박스 안에서 큰 영역 중앙값과 다른 픽셀(=글자·윤곽)을 찾아 주변 천 무늬로 메운다.
   draw_name(rgb, text, box, fill, outline, font) : 박스 가운데에 글자를 맞춰 그림(글자 폭에 맞춰 크기 자동)."""
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

BOX = (40, 72, 215, 144)          # 글자를 그릴 자리 (512 기준)
DETECT = (44, 78, 212, 148)       # 지울 글자를 찾는 범위 (옆 테두리선은 경계에 닿아 제외됨)
FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf", "C:/Windows/Fonts/arialbi.ttf"]
CJK = ["/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc", "C:/Windows/Fonts/malgunbd.ttf", "C:/Windows/Fonts/msgothic.ttc"]

def erase_name(rgb, box=DETECT, thr=46, grow=2, seed=1, edge_rule=True):
    """글자·윤곽을 찾아(큰 영역 중앙값과 다른 픽셀) 지운 뒤, 천의 잔 무늬(노이즈)를 다시 입힌다.
    박스 가장자리에 닿는 덩어리(= 옆 테두리선)는 글자가 아니므로 건드리지 않는다."""
    x0, y0, x1, y1 = box; out = rgb.copy()
    ref = rgb[y1 + 6:y1 + 30, x0 + 10:x1 - 10].reshape(-1, 3)
    base = np.median(ref, 0).astype(np.float32)               # 글자 아래 깨끗한 천 색
    col = np.abs(rgb.astype(np.float32) - base[None, None, :]).max(2)
    sub = (col[y0:y1, x0:x1] > thr).astype(np.uint8)
    sub = cv2.dilate(sub, np.ones((3, 3), np.uint8), iterations=grow)
    n, lab = cv2.connectedComponents(sub)
    keep = np.zeros_like(sub)
    for i in range(1, n):
        m = lab == i
        if m.sum() < 8: continue
        ys, xs = np.where(m)
        if edge_rule and (xs.min() <= 0 or xs.max() >= sub.shape[1] - 1 or ys.min() <= 0 or ys.max() >= sub.shape[0] - 1): continue
        keep[m] = 1
    mk = np.zeros(rgb.shape[:2], np.uint8); mk[y0:y1, x0:x1] = keep * 255
    mk2 = cv2.dilate(mk, np.ones((5, 5), np.uint8), iterations=2)       # 글자 둘레 번짐(헤일로)까지 넉넉히 비우고
    box_m = np.zeros_like(mk); box_m[y0:y1, x0:x1] = 255; mk2 = cv2.bitwise_and(mk2, box_m)
    mk = mk2
    res = cv2.inpaint(out, mk, 7, cv2.INPAINT_TELEA).astype(np.float32)
    # 천 무늬: 박스 아래 깨끗한 띠에서 고주파 세기를 재서 지운 자리에 입힘
    hp = rgb.astype(np.float32) - cv2.GaussianBlur(rgb, (0, 0), 1.5).astype(np.float32)
    ref = hp[y1 + 6:y1 + 30, x0 + 10:x1 - 10]; sd = ref.reshape(-1, 3).std(0) if ref.size else np.zeros(3)
    rng = np.random.default_rng(seed); nz = rng.normal(0, 1, rgb.shape).astype(np.float32)
    nz = cv2.GaussianBlur(nz, (0, 0), 0.6) * sd[None, None, :] * 1.6
    w = cv2.GaussianBlur(mk.astype(np.float32) / 255, (0, 0), 1.2)[..., None]
    res = res + nz * w
    return np.clip(res, 0, 255).astype(np.uint8), mk

def _font(text, size):
    cjk = any(ord(c) > 0x2E80 for c in text)
    for p in (CJK if cjk else FONTS):
        try: return ImageFont.truetype(p, size)
        except Exception: pass
    return ImageFont.load_default()

def draw_name(rgb, text, box=BOX, fill=(255, 255, 255), outline=(0, 0, 0), ow=2, spacing=0):
    x0, y0, x1, y1 = box; W, H = x1 - x0, y1 - y0
    S = 4                                         # 4배로 그려서 줄여 부드럽게
    size = 200
    while size > 8:
        f = _font(text, size * S // 4)
        bb = f.getbbox(text); tw, th = bb[2] - bb[0], bb[3] - bb[1]
        if tw <= (W - 2 * ow - 4) * S and th <= (H - 2 * ow) * S: break
        size -= 4
    lay = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    pos = ((W * S - tw) // 2 - bb[0], (H * S - th) // 2 - bb[1])
    d.text(pos, text, font=f, fill=fill + (255,), stroke_width=ow * S, stroke_fill=outline + (255,))
    lay = lay.resize((W, H), Image.LANCZOS)
    base = Image.fromarray(rgb).convert("RGBA"); base.alpha_composite(lay, (x0, y0))
    return np.array(base.convert("RGB"))


# ───── 04 의 글자를 그대로 잘라 붙이기 (한자·로고용) ─────
SRC_REGION = (58, 322, 200, 408)     # 04 buni 에서 가슴 팀명이 있는 대략의 범위 (512 기준)

def extract_text(img04, region=SRC_REGION, thr=40, pad=2):
    """04 이미지에서 글자만 RGBA 로 떼어낸다(천 색과 다른 정도 = 알파). → (RGBA, bbox) 못 찾으면 (None,None)"""
    x0, y0, x1, y1 = region; sub = img04[y0:y1, x0:x1].astype(np.float32)
    base = np.median(sub.reshape(-1, 3), 0)
    dev = np.abs(sub - base[None, None, :]).max(2)
    m = (dev > thr).astype(np.uint8); m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1)
    n, lab = cv2.connectedComponents(m); keep = np.zeros_like(m)
    for i in range(1, n):
        c = lab == i; ys, xs = np.where(c)
        if c.sum() < 25: continue
        if xs.min() <= 0 or xs.max() >= m.shape[1] - 1 or ys.min() <= 0 or ys.max() >= m.shape[0] - 1: continue
        keep[c] = 1
    if keep.sum() == 0: return None, None
    ys, xs = np.where(keep); bx0, bx1, by0, by1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, m.shape[1]), max(ys.min() - pad, 0), min(ys.max() + pad + 1, m.shape[0])
    a = np.clip((dev - thr * 0.35) / (thr * 1.3), 0, 1) * cv2.dilate(keep, np.ones((3, 3), np.uint8)).astype(np.float32)
    al = np.clip(a, 1e-3, 1)[..., None]
    colr = np.clip(base[None, None, :] + (sub - base[None, None, :]) / al, 0, 255)       # 천 색과 섞인 가장자리를 원래 글자색으로
    rgba = np.dstack([colr, a * 255]).astype(np.uint8)[by0:by1, bx0:bx1]
    return rgba, (x0 + bx0, y0 + by0, x0 + bx1, y0 + by1)

def paste_text(rgb, rgba, box=BOX, max_w=150, max_h=52):
    """글자 RGBA 를 box 가운데에, 최대 max_w×max_h 안에서 비율 유지로 키워/줄여 붙인다."""
    h, w = rgba.shape[:2]; s = min(max_w / w, max_h / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    r = cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    x0, y0, x1, y1 = box; ox, oy = x0 + (x1 - x0 - nw) // 2, y0 + (y1 - y0 - nh) // 2
    base = Image.fromarray(rgb).convert("RGBA"); base.alpha_composite(Image.fromarray(r, "RGBA"), (ox, oy))
    return np.array(base.convert("RGB"))


def extract_text2(img04, box, thr=34, k=17, dark=None, edge=True):
    """box 안에서 글자를 알파로 분리. 밝은 글자/어두운 글자를 자동 판별(모폴로지로 천 밝기 추정, 접힌 주름 영향이 작다).
    글자색은 알파가 큰 픽셀의 중앙값(한 가지 색), 알파는 천과의 밝기 차이. → RGBA (box 크기)"""
    x0, y0, x1, y1 = box; sub = img04[y0:y1, x0:x1]
    g = cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg_dark = cv2.morphologyEx(g, cv2.MORPH_CLOSE, ker)       # 어두운 글자를 지운 배경
    bg_light = cv2.morphologyEx(g, cv2.MORPH_OPEN, ker)       # 밝은 글자를 지운 배경
    dd, dl = np.clip(bg_dark - g, 0, None), np.clip(g - bg_light, 0, None)
    med = float(np.median(g))
    if dark is not None: d = dd if dark else dl      # 글자 밝기를 직접 지정(None=자동)
    elif med > 160: d = dd                              # 밝은 천(홈) → 어두운 글자
    elif med < 100: d = dl                            # 어두운 천 → 밝은 글자
    else: d = dd if (dd > 2 * thr).sum() >= (dl > 2 * thr).sum() else dl
    a = np.clip((d - thr) / (thr * 0.9), 0, 1)
    m = (a > 0).astype(np.uint8); n_, lab = cv2.connectedComponents(m)       # 천 무늬에서 올라온 작은 점 제거
    for i in range(1, n_):
        c = lab == i; ys, xs = np.where(c)
        if c.sum() < 14 or (edge and (xs.min() <= 1 or xs.max() >= m.shape[1] - 2)):      # 점 / 옆 테두리선(상자 좌우 끝에 닿음) 제거
            a[c] = 0
    a = cv2.GaussianBlur(a, (0, 0), 0.5)
    strong = a > 0.8
    colr = np.median(sub[strong].reshape(-1, 3), 0) if strong.sum() > 20 else np.array([0, 0, 0])
    rgba = np.dstack([np.tile(colr, (*a.shape, 1)), a * 255]).astype(np.uint8)
    ys, xs = np.where(a > 0.15)
    if len(xs) == 0: return None
    return rgba[max(ys.min() - 1, 0):ys.max() + 2, max(xs.min() - 1, 0):xs.max() + 2]

TEXT_BOX04 = {   # 04 buni(512) 에서 팀명이 있는 자리 (눈으로 잡은 값; 팀마다 다름)
    'lc': (62, 340, 195, 398), 'mi': (66, 332, 190, 392), 'ny': (58, 334, 195, 392),
    'sa': (62, 336, 192, 394), 'po': (54, 336, 203, 400),
}

DARK_TEXT = {('ny', 'away'): True}      # 자동 판별이 틀리는 곳만 직접 지정 (어두운 글자=True)
EDGE_OFF = {'po'}                      # 로고가 상자 끝까지 뻗는 팀(옆 테두리선 제거 규칙을 끈다)
