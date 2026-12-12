# -*- coding: utf-8 -*-
"""
06 유니폼 틀(bosthome.viv / bostaway.viv)에 색이식한 buni(PNG)와 팀색을 넣어 새 viv 를 만든다.
  - buni(512x512 DXT3): 새 PNG 로 교체. 원본과 달라진 4x4 블록만 새로 압축(알파 바이트·안 달라진 블록은 원본 그대로)
  - 번호(_num.fsh nbk*/nfr*), _size.fsh 의 번호 2장, bosthomer 의 작은 색 견본: 초록 부분만 팀색으로(알파 유지)
  - blet(글자 도감 256x64 DXT3): 초록 부분만 팀색으로
  - 나머지 항목(_nreg, buninormal, ...)은 원본 바이트 그대로
  - viv 안 파일 이름은 --name 접두어로 바꾼다(예: bosthome → clhome). 파일 안 텍스처 태그에는 팀 이름이 없다(확인함).
주의: 바뀐 항목은 RefPack 압축 없이 그대로 저장한다(원본 bosthome.fsh 도 비압축이라 가능하다고 보지만 게임 안 동작은 미확인).
사용: python NBA06_유니폼_포장.py --viv bosthome.viv --buni 홈_buni.png --color 160,16,152 --name clhome --out clhome.viv
"""
import os, sys, struct, argparse, importlib.util
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent

def _load(fn, name):
    spec = importlib.util.spec_from_file_location(name, HERE / fn); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
FP = _load("NBA06_얼굴_BMP를_FSH로.py", "fp")          # DXT 블록 압축/해제 재사용 (tkinter 없어도 동작)
PM = _load("NBA06_포트릿_BIG모듈.py", "pm")            # RefPack 풀기 재사용
UC = _load("NBA04to06_유니폼_색이식_시험.py", "uc")    # 초록 → 팀색 recolor 재사용
X = FP.X


# ───────── viv ─────────
def read_viv(d):
    if d[:4] != b"BIGF": raise ValueError("BIGF 가 아닙니다")
    n, hs = struct.unpack(">II", d[8:16]); p = 16; E = []
    for _ in range(n):
        o, s = struct.unpack(">II", d[p:p + 8]); z = d.index(b"\0", p + 8)
        E.append([d[p + 8:z].decode("latin1"), d[o:o + s]]); p = z + 1
    return E, d[p:hs]

def build_viv(E, trailer=b""):
    """이 틀 viv 의 배치를 그대로 따른다: 헤더 바로 뒤에 항목이 빈틈없이 이어지고, 4~8바이트 전체크기는 빅엔디언."""
    hs = 16 + sum(9 + len(n.encode("latin1")) for n, _ in E) + len(trailer)
    offs = []; pos = hs
    for _, b in E: offs.append(pos); pos += len(b)
    out = bytearray(b"BIGF" + struct.pack(">I", pos) + struct.pack(">II", len(E), hs))
    for (n, b), o in zip(E, offs): out += struct.pack(">II", o, len(b)) + n.encode("latin1") + b"\0"
    out += trailer
    for _, b in E: out += b
    return bytes(out)

def entry_data(b):
    return PM.refdec(b) if b[:2] == b"\x10\xfb" else b


# ───────── fsh ─────────
def fsh_entries(f):
    n = struct.unpack(">I", f[8:12])[0]; p = 16; r = []
    for _ in range(n):
        o, s = struct.unpack(">II", f[p:p + 8]); z = f.index(b"\0", p + 8); r.append((f[p + 8:z].decode("latin1"), o, s)); p = z + 1
    return r

def tex_info(f, tag):
    es = fsh_entries(f); order = sorted(es, key=lambda e: e[1]); d = {t: (o, s) for t, o, s in es}
    off, _ = d[tag]; nxt = [o for _, o, _ in order if o > off]
    end = nxt[0] if nxt else len(f)
    fmt = f[off]; rel = struct.unpack_from("<I", f, off + 8)[0]; W, H = struct.unpack_from("<II", f, off + 24)
    mips = ((f[off + 1] | f[off + 2] << 8 | f[off + 3] << 16) >> 20) & 15
    return dict(off=off, end=end, fmt=fmt, ds=off + rel, W=W, H=H, mips=mips)

def read_rgb(f, tag):
    t = tex_info(f, tag)
    if t["fmt"] == 0x7D:
        a = np.frombuffer(f, np.uint8, t["W"] * t["H"] * 4, t["ds"]).reshape(t["H"], t["W"], 4); return a[..., [2, 1, 0]].copy()
    if t["fmt"] in (96, 97):
        nb = ((t["W"] + 3) // 4) * ((t["H"] + 3) // 4) * (8 if t["fmt"] == 96 else 16)
        return np.frombuffer(X.decode_dxt_level(bytes(f[t["ds"]:t["ds"] + nb]), t["W"], t["H"], t["fmt"]), np.uint8).reshape(t["H"], t["W"], 4)[..., :3].copy()
    raise ValueError("지원 안 하는 형식 0x%02X" % t["fmt"])

def write_bgra_rgb(f, tag, rgb):
    """0x7D(BGRA 비압축) 텍스처의 RGB 만 교체 (알파 유지)"""
    t = tex_info(f, tag); out = bytearray(f)
    a = np.frombuffer(f, np.uint8, t["W"] * t["H"] * 4, t["ds"]).reshape(t["H"], t["W"], 4).copy()
    a[..., 0], a[..., 1], a[..., 2] = rgb[..., 2], rgb[..., 1], rgb[..., 0]
    out[t["ds"]:t["ds"] + a.size] = a.tobytes(); return bytes(out)

def pack_dxt(fsh, tag, rgb_new, tol=4):
    """DXT1/3 텍스처의 RGB 를 교체. 원본과 tol 넘게 달라진 4x4 블록만 새로 압축하고(DXT3 알파 8바이트는 그대로),
    밉맵은 새 이미지를 BOX 로 줄여 같은 방식으로 교체. → (새 fsh, 레벨별 [가로,세로,바뀐 블록,전체 블록])"""
    t = tex_info(fsh, tag); fmt, W, H, mips = t["fmt"], t["W"], t["H"], t["mips"]
    if fmt not in (96, 97): raise ValueError("DXT 가 아닙니다")
    bb = 8 if fmt == 96 else 16; out = bytearray(fsh); p = t["ds"]; w, h = W, H
    img = Image.fromarray(rgb_new)
    if img.size != (W, H): img = img.resize((W, H), Image.LANCZOS)
    cur = np.asarray(img, np.float32); changed_top = None; stat = []
    for lv in range(mips + 1):
        nb = ((w + 3) // 4) * ((h + 3) // 4) * bb; seg = bytes(fsh[p:p + nb])
        orig = np.frombuffer(X.decode_dxt_level(seg, w, h, fmt), np.uint8).reshape(h, w, 4)[..., :3]
        cand = np.clip(np.round(cur), 0, 255).astype(np.uint8)
        ob, nb_ = FP.blocks_of(orig), FP.blocks_of(cand)
        diff = np.abs(nb_.astype(np.int32) - ob.astype(np.int32)).max((2, 3))
        if lv == 0: changed = diff > tol; changed_top = changed.copy()
        else:
            f = 2 ** lv; by, bx = max(1, h // 4), max(1, w // 4); ct = changed_top; changed = np.zeros((by, bx), bool)
            for yy in range(by):
                for xx in range(bx):
                    y0, y1 = yy * f, min(ct.shape[0], (yy + 1) * f); x0, x1 = xx * f, min(ct.shape[1], (xx + 1) * f)
                    changed[yy, xx] = ct[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)].any()
        ids = np.argwhere(changed); newseg = bytearray(seg)
        if len(ids):
            enc = FP.encode_blocks(nb_[changed]); bxn = (w + 3) // 4
            for (yy, xx), e in zip(ids, enc):
                q = (yy * bxn + xx) * bb + (0 if fmt == 96 else 8); newseg[q:q + 8] = bytes(e)
        out[p:p + nb] = newseg; stat.append((w, h, int(changed.sum()), int(changed.size))); p += nb
        w2, h2 = max(1, w // 2), max(1, h // 2)
        if (w2, h2) != (w, h):
            cur = np.asarray(Image.fromarray(np.clip(np.round(cur), 0, 255).astype(np.uint8)).resize((w2, h2), Image.BOX), np.float32)
        w, h = w2, h2
    if p > t["end"]: raise ValueError("데이터 길이 불일치")
    return bytes(out), stat

def recolor_rgb(rgb, target):
    out, m = UC.recolor(rgb, target); return out, m


# ───────── 팀 하나 ─────────
def make_team_viv(viv_bytes, buni_rgb, target, name, old=None):
    """viv_bytes: 06 틀(bosthome/bostaway). buni_rgb: (512,512,3) 색이식·팀명 완료 이미지. target: 팀색(RGB).
    → (새 viv bytes, 보고 dict)"""
    E, trailer = read_viv(viv_bytes)
    if old is None:
        stem = [n for n, _ in E if n.endswith(".fsh") and "_" not in n and not n.endswith("r.fsh")][0]; old = stem[:-4]
    rep = {}; new = []
    for n, b in E:
        f = bytearray(entry_data(b)); f = bytes(f); nn = n.replace(old, name, 1)
        if n == old + ".fsh":
            f, st = pack_dxt(f, "texture0:buni", buni_rgb); rep["buni 블록(레벨별 바뀜/전체)"] = st
            rgb, m = recolor_rgb(read_rgb(f, "texture0:blet"), target)
            f, st2 = pack_dxt(f, "texture0:blet", rgb); rep["blet"] = st2
        elif n == old + "_num.fsh":
            k = 0
            for t, _, _ in fsh_entries(f):
                if t.startswith(("nbk", "nfr")) and tex_info(f, t)["fmt"] == 0x7D:
                    rgb, m = recolor_rgb(read_rgb(f, t), target)
                    if (m > 0.5).any(): f = write_bgra_rgb(f, t, rgb); k += 1
            rep["번호 장수"] = k
        elif n == old + "_size.fsh":
            for t in ("nfr0", "nbk0"):
                rgb, m = recolor_rgb(read_rgb(f, t), target); f = write_bgra_rgb(f, t, rgb)
        elif n == old + "r.fsh":
            rgb, m = recolor_rgb(read_rgb(f, "texture0:bunir"), target); f = write_bgra_rgb(f, "texture0:bunir", rgb)
        else:
            new.append([nn, b]); continue          # 안 건드린 항목은 원본(압축 그대로) 바이트
        new.append([nn, b if f == entry_data(b) else f])     # 내용이 안 바뀌었으면 원본(압축 그대로) 바이트 유지
    return build_viv(new, trailer), rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--viv", required=True); ap.add_argument("--buni", required=True); ap.add_argument("--color", required=True)
    ap.add_argument("--name", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    col = tuple(int(x) for x in a.color.split(","))
    data, rep = make_team_viv(open(a.viv, "rb").read(), np.asarray(Image.open(a.buni).convert("RGB")), col, a.name)
    open(a.out, "wb").write(data); print("저장:", a.out, len(data), rep)

if __name__ == "__main__":
    main()
