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

def erase_name(rgb, box=DETECT, thr=46, grow=2, seed=1):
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
        if xs.min() <= 0 or xs.max() >= sub.shape[1] - 1 or ys.min() <= 0 or ys.max() >= sub.shape[0] - 1: continue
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
