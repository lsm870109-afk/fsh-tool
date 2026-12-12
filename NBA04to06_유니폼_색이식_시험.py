# -*- coding: utf-8 -*-
"""
04 유니폼의 팀 색을 06 유니폼 틀(bosthome/bostaway 형식)에 옮기는 시험 도구 (이미지 단계, fsh/viv 저장은 아직 안 함)
- 06 buni(512x512)의 초록 부분(트림·바탕·번호)을 04 buni 에서 뽑은 팀 색으로 다시 칠한다. 주름·질감(밝기 변화)은 06 것을 유지.
- 06 가슴 글자(Tsukubu 등)는 지우고(inpaint), 04 글자 그림(예: HIKETA)을 잘라 붙인다.
- 06 번호 그림(앞/뒤 0~9)도 같은 색으로 다시 칠한다.
사용: python NBA04to06_유니폼_색이식_시험.py --b04 04_buni.bmp --b06 06_buni.png --out 결과폴더 [--text-box x0,y0,x1,y1] [--src-text x0,y0,x1,y1]
"""
import os, argparse
import numpy as np, cv2
from PIL import Image

def hsv(rgb): return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)

def team_color(img04, sat_min=0.45, val_min=0.35):
    """04 buni 에서 가장 채도 높은 대표색(트림/바탕 색)"""
    h = hsv(img04); m = (h[..., 1] / 255 > sat_min) & (h[..., 2] / 255 > val_min)
    if m.sum() < 200: return None
    px = img04[m].reshape(-1, 3); v = h[..., 2][m]; top = px[v >= np.percentile(v, 55)]   # 그림자로 어두워진 화소는 빼고 밝은 쪽 절반의 중앙값
    return np.median(top, axis=0)

def green_mask(rgb, smin=0.22):
    h = hsv(rgb); H, S = h[..., 0] * 2, h[..., 1] / 255      # H: 0~360
    m = ((H > 70) & (H < 175) & (S > smin)).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), 0.8), H, S

def recolor(rgb06, target, ref_v=None):
    """06 의 초록 영역을 target 색으로. 밝기 변화는 유지(초록 영역 밝기 중앙값을 기준)."""
    m, H, S = green_mask(rgb06)
    v = hsv(rgb06)[..., 2]
    sel = m > 0.5
    if ref_v is None: ref_v = float(np.median(v[sel])) if sel.sum() > 50 else 128.0
    f = np.clip(v / max(ref_v, 1.0), 0, 1.6)[..., None]
    col = np.clip(np.asarray(target, np.float32)[None, None, :] * f, 0, 255)
    out = rgb06.astype(np.float32) * (1 - m[..., None]) + col * m[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), m

def erase_text(rgb, box, mask_src):
    x0, y0, x1, y1 = box; mk = np.zeros(rgb.shape[:2], np.uint8)
    sub = mask_src[y0:y1, x0:x1] > 0.12
    mk[y0:y1, x0:x1] = sub.astype(np.uint8) * 255
    mk = cv2.dilate(mk, np.ones((3, 3), np.uint8), iterations=2)
    return cv2.inpaint(rgb, mk, 6, cv2.INPAINT_TELEA), mk

def recolor_numbers(arr_bgra_list, target):
    """06 번호 그림(RGBA 배열 목록)의 초록을 target 색으로. 알파는 그대로."""
    out = []
    for a in arr_bgra_list:
        rgb = a[..., :3]; rec, m = recolor(rgb, target)
        out.append(np.dstack([rec, a[..., 3]]))
    return out

def paste_text(base, img04, src_box, dst_center, dst_w):
    x0, y0, x1, y1 = src_box; crop = img04[y0:y1, x0:x1]
    v = hsv(crop)[..., 2] / 255; a = (v < 0.32).astype(np.uint8) * 255
    a = cv2.dilate(a, np.ones((3, 3), np.uint8), iterations=1); a = cv2.GaussianBlur(a, (0, 0), 0.9).astype(np.float32) / 255
    s = dst_w / (x1 - x0); nw, nh = int(round((x1 - x0) * s)), int(round((y1 - y0) * s))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC); a = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_LINEAR)
    cx, cy = dst_center; X0, Y0 = int(cx - nw / 2), int(cy - nh / 2); out = base.astype(np.float32).copy()
    out[Y0:Y0 + nh, X0:X0 + nw] = out[Y0:Y0 + nh, X0:X0 + nw] * (1 - a[..., None]) + crop * a[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--b04", required=True); ap.add_argument("--b06", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--text-box", default="40,80,215,150"); ap.add_argument("--src-text", default="55,338,200,388"); ap.add_argument("--dst-center", default="128,114"); ap.add_argument("--dst-w", type=float, default=150)
    ap.add_argument("--target", default=None, help="R,G,B 직접 지정(없으면 04 에서 자동)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    i04 = np.asarray(Image.open(a.b04).convert("RGB")); i06 = np.asarray(Image.open(a.b06).convert("RGB"))
    tc = np.array([float(x) for x in a.target.split(",")]) if a.target else team_color(i04)
    print("04 팀 대표색", tc)
    rec, m = recolor(i06, tc)
    tb = [int(x) for x in a.text_box.split(",")]
    erased, _ = erase_text(rec, tb, green_mask(i06)[0])
    pasted = paste_text(erased, i04, [int(x) for x in a.src_text.split(",")], [float(x) for x in a.dst_center.split(",")], a.dst_w)
    Image.fromarray(rec).save(os.path.join(a.out, "1_색만바꿈.png")); Image.fromarray(pasted).save(os.path.join(a.out, "2_글자교체.png"))
    return pasted, tc

if __name__ == "__main__": main()
