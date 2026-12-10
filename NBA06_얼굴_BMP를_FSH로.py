# -*- coding: utf-8 -*-
"""
06 선수 얼굴 BMP(이식 결과)를 원래 06 fsh에 도로 넣어 새 fsh를 만든다.
- 원본 fsh를 틀로 쓰고, 머리 텍스처(태그에 'head' 포함, DXT1(96)/DXT3(97))의 픽셀 데이터만 바꾼다.
  헤더·디렉터리·다른 항목·파일 크기는 그대로다(바이트 비교로 검증).
- 원본과 달라진 4x4 블록만 새로 압축하고, 안 달라진 블록(눈·입술·이빨 띠 등)은 원본 바이트를 그대로 둔다.
- 밉맵은 새 이미지를 줄여서 만들되, 위와 같은 방식으로 달라진 부분만 교체한다.
- 만든 fsh를 다시 풀어서(디코드) 목표 BMP와 비교한 PSNR 등을 CSV로 남긴다.
사용: python NBA06_얼굴_BMP를_FSH로.py --fsh 원본06_fsh폴더 --bmp 이식결과BMP폴더 --out 출력폴더 [--suffix _06배치_톤조정] [--only 이름 ...]
  BMP 파일명: 이름{suffix}.bmp  ↔  원본 fsh: 이름.fsh (대소문자 무시)
"""
import os, sys, csv, glob, struct, argparse, tempfile, importlib.util
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
def load_extractor():
    if "tkinter" not in sys.modules:
        try: import tkinter  # noqa
        except Exception:
            from unittest import mock
            for m in ("tkinter", "tkinter.ttk", "tkinter.filedialog", "tkinter.messagebox", "tkinter.scrolledtext"): sys.modules[m] = mock.MagicMock()
    spec = importlib.util.spec_from_file_location("fshx", HERE / "fsh일괄추출.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
X = load_extractor()

def to565(c):
    c = np.asarray(c, np.int32)
    return ((c[..., 0] * 31 + 127) // 255 << 11) | ((c[..., 1] * 63 + 127) // 255 << 5) | ((c[..., 2] * 31 + 127) // 255)

def from565(v):
    v = np.asarray(v, np.int32)
    return np.stack([((v >> 11) & 31) * 255 // 31, ((v >> 5) & 63) * 255 // 63, (v & 31) * 255 // 31], -1)

def encode_blocks(px):
    """px: (N,16,3) uint8 → (N,8) bytes DXT1 (4색 모드, c0>c1). 주성분 축 양끝점 + 최근접 인덱스."""
    N = px.shape[0]; f = px.astype(np.float32)
    mean = f.mean(1, keepdims=True); d = f - mean
    cov = np.einsum("nki,nkj->nij", d, d)
    w, v = np.linalg.eigh(cov); axis = v[:, :, -1]                       # (N,3)
    proj = np.einsum("nki,ni->nk", d, axis)
    lo = mean[:, 0] + axis * proj.min(1)[:, None]; hi = mean[:, 0] + axis * proj.max(1)[:, None]
    best = None
    c0 = to565(np.clip(np.round(hi), 0, 255)); c1 = to565(np.clip(np.round(lo), 0, 255))
    flat = (px.max(1) == px.min(1)).all(1)
    c0 = np.where(flat, to565(px[:, 0]), c0); c1 = np.where(flat, to565(px[:, 0]), c1)
    sw = c0 < c1; c0, c1 = np.where(sw, c1, c0), np.where(sw, c0, c1)
    eq = c0 == c1                                                         # 같으면 4색 모드가 안 되니 c1을 한 칸 낮춘다(없으면 c0를 올림)
    c1 = np.where(eq & (c1 > 0), c1 - 1, c1); c0 = np.where(eq & (c0 == c1), c0 + 1, c0)
    A, B = from565(c0), from565(c1)
    pal = np.stack([A, B, (2 * A + B) // 3, (A + 2 * B) // 3], 1)         # 원본 디코더와 같은 식
    dist = ((px[:, :, None, :].astype(np.int32) - pal[:, None, :, :]) ** 2).sum(-1)
    idx = dist.argmin(2).astype(np.uint32)
    bits = np.zeros(N, np.uint32)
    for i in range(16): bits |= idx[:, i] << (2 * i)
    out = np.zeros((N, 8), np.uint8)
    out[:, 0] = c0 & 255; out[:, 1] = c0 >> 8; out[:, 2] = c1 & 255; out[:, 3] = c1 >> 8
    for k in range(4): out[:, 4 + k] = (bits >> (8 * k)) & 255
    return out

def blocks_of(img):          # (H,W,3) → (by,bx,16,3)
    H, W = img.shape[:2]; by, bx = H // 4, W // 4
    return img[:by * 4, :bx * 4].reshape(by, 4, bx, 4, 3).transpose(0, 2, 1, 3, 4).reshape(by, bx, 16, 3)

def pack_one(fsh, bmp_path, tol=4):
    """반환: (새 fsh bytes, 정보 dict)"""
    count = struct.unpack_from(">I", fsh, 8)[0]; pos = 16; ents = []
    for _ in range(count):
        off, size = struct.unpack_from(">II", fsh, pos); pos += 8
        end = fsh.find(b"\0", pos); tag = fsh[pos:end].decode("latin-1"); pos = end + 1; ents.append((off, tag))
    order = sorted(ents); declared = struct.unpack_from("<I", fsh, 4)[0]
    tgt = [e for e in ents if "head" in e[1].lower() and fsh[e[0]] in (96, 97)]
    if not tgt: raise ValueError("머리(head) DXT 항목을 찾지 못함")
    off, tag = tgt[0]; nxt = [o for o, _ in order if o > off]; end = nxt[0] if nxt else min(declared or len(fsh), len(fsh))
    fmt = fsh[off]; rel = struct.unpack_from("<I", fsh, off + 8)[0]; W, H = struct.unpack_from("<II", fsh, off + 24)
    mips = ((fsh[off + 1] | fsh[off + 2] << 8 | fsh[off + 3] << 16) >> 20) & 15
    bb = 8 if fmt == 96 else 16; ds = off + rel
    img = Image.open(bmp_path).convert("RGB")
    if img.size != (W, H): img = img.resize((W, H), Image.LANCZOS)
    new_top = np.asarray(img, np.uint8)
    out = bytearray(fsh); p = ds; w, h = W, H; changed_top = None; stat = []
    cur_new = new_top.astype(np.float32)
    for lv in range(mips + 1):
        nb = ((w + 3) // 4) * ((h + 3) // 4) * bb; seg = bytes(fsh[p:p + nb])
        o_rgba = np.frombuffer(X.decode_dxt_level(seg, w, h, fmt), np.uint8).reshape(h, w, 4)
        orig = o_rgba[..., :3]
        cand = np.clip(np.round(cur_new), 0, 255).astype(np.uint8)
        ob, nb_ = blocks_of(orig), blocks_of(cand)
        diff = np.abs(nb_.astype(np.int32) - ob.astype(np.int32)).max((2, 3))
        if lv == 0:
            changed = diff > tol; changed_top = changed.copy()
        else:                                                      # 윗단계에서 달라진 영역에 걸치는 블록만 교체
            f = 2 ** lv; by, bx = changed.shape if False else (max(1, h // 4), max(1, w // 4))
            ct = changed_top; changed = np.zeros((by, bx), bool)
            for yy in range(by):
                for xx in range(bx):
                    y0, y1 = yy * 4 * f // 4, min(ct.shape[0], (yy * 4 + 4) * f // 4 + 0); x0, x1 = xx * 4 * f // 4, min(ct.shape[1], (xx * 4 + 4) * f // 4 + 0)
                    changed[yy, xx] = ct[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)].any()
        ids = np.argwhere(changed); newseg = bytearray(seg)
        if len(ids):
            enc = encode_blocks(nb_[changed])                    # 달라진 블록만
            bxn = (w + 3) // 4
            for (yy, xx), e in zip(ids, enc):
                q = (yy * bxn + xx) * bb + (0 if fmt == 96 else 8)
                newseg[q:q + 8] = bytes(e)
        out[p:p + nb] = newseg; stat.append((w, h, int(changed.sum()), int(changed.size)))
        p += nb
        w2, h2 = max(1, w // 2), max(1, h // 2)
        cur_new = np.asarray(Image.fromarray(np.clip(np.round(cur_new), 0, 255).astype(np.uint8)).resize((w2, h2), Image.BOX), np.float32) if (w2, h2) != (w, h) else cur_new
        w, h = w2, h2
    assert p == end, "데이터 길이 불일치"
    return bytes(out), dict(tag=tag, fmt=fmt, W=W, H=H, mips=mips, levels=stat, ds=ds, end=end)

def psnr(a, b):
    m = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean(); return 99.0 if m == 0 else 10 * np.log10(255 ** 2 / m)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fsh", required=True); ap.add_argument("--bmp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--suffix", default="_06배치_톤조정"); ap.add_argument("--only", nargs="*", default=None); ap.add_argument("--tol", type=int, default=4)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    fshs = {Path(f).stem.lower(): f for f in glob.glob(os.path.join(a.fsh, "*.fsh"))}
    bmps = {Path(f).stem[:-len(a.suffix)].lower(): f for f in glob.glob(os.path.join(a.bmp, f"*{a.suffix}.bmp"))}
    names = sorted(set(fshs) & set(bmps)); names = [n for n in names if not a.only or n in [x.lower() for x in a.only]]
    rep = [["이름", "원본fsh", "크기", "교체블록(0단계)", "전체블록(0단계)", "PSNR_목표대비", "PSNR_띠(안바뀐부분)", "헤더외_바이트_동일", "결과"]]; ok = 0
    for n in names:
        src = open(fshs[n], "rb").read()
        try:
            new, info = pack_one(src, bmps[n], a.tol)
            # 검증 1: 파일 길이 같고, 데이터 구간 밖은 바이트 동일
            same_out = len(new) == len(src) and new[:info["ds"]] == src[:info["ds"]] and new[info["end"]:] == src[info["end"]:]
            op = os.path.join(a.out, os.path.basename(fshs[n])); open(op, "wb").write(new)
            # 검증 2: 다시 풀어서 목표와 비교
            with tempfile.TemporaryDirectory() as td:
                X.parse_shpf_to_bmps(new, "t", Path(td)); got = [f for f in glob.glob(os.path.join(td, "*.bmp")) if "head" in f.lower()][0]
                g = np.asarray(Image.open(got).convert("RGB"), np.uint8)
                X.parse_shpf_to_bmps(src, "o", Path(td)); o = np.asarray(Image.open([f for f in glob.glob(os.path.join(td, "o_*head*.bmp"))][0]).convert("RGB"), np.uint8)
            t = np.asarray(Image.open(bmps[n]).convert("RGB").resize((info["W"], info["H"])), np.uint8)
            strip = slice(int(info["H"] * .88), info["H"])
            ch0 = info["levels"][0]
            rep.append([n, os.path.basename(fshs[n]), f'{info["W"]}x{info["H"]}', ch0[2], ch0[3], f"{psnr(g, t):.1f}", f"{psnr(g[strip], o[strip]):.1f}", "예" if same_out else "아니오", "성공"]); ok += 1
        except Exception as e:
            rep.append([n, os.path.basename(fshs[n]), "", "", "", "", "", "", f"실패: {e}"])
    with open(os.path.join(a.out, "fsh_저장_보고.csv"), "w", newline="", encoding="utf-8-sig") as f: csv.writer(f).writerows(rep)
    print(f"{ok}/{len(names)} 성공 → {a.out}")
    for r in rep[1:6]: print(r)

if __name__ == "__main__":
    main()
