#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NBA Live 06  logos~*.big (팀 로고) 일괄 교체 도구 — 명령줄판.

  입력 : 템플릿 로고 BIG 10개(예: atla 의 logos~...~at.big 들) + 팀별 PNG 두 장
         <팀코드>/ball.png  = 공 + 글자 풀컬러 로고 (정사각에 가깝게, 투명 배경)
         <팀코드>/text.png  = 글자만 있는 로고 (투명 배경)         ← 없으면 글자만 쓰는 3종은 건너뜀
  출력 : logos~<종류>~<팀코드><접미>.big  (원본 BIG 와 같은 크기·구조, 이미지와 이름만 교체)

  배치 규칙(= 원본 이미지의 '내용이 차지한 영역'에 새 그림을 맞춤)
    large_l / jsel / lg_ngc : 공 로고를 원본 영역 안에 맞춰 넣음 (jsel·lg_ngc 는 원본처럼 반투명 알파)
    pause / NGCpause / port_lrg : 공 로고를 원본 글자 폭에 맞춰 키운 뒤 가운데를 잘라 가로 배너로
    overlays / medium / wordmark : 글자 로고를 원본 영역 안에 맞춰 넣음
    PDA : 기기 틀이 그림에 구워져 있어 기본은 건너뜀(--pda 를 주면 흑백 로고를 틀 위에 얹음, 미검증)
  ※ 게임에서 확인된 것은 없음. 배치/자름 비율은 원본 영역을 흉내낸 추정.
"""
import sys, struct, argparse, importlib.util
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
def _load(fn, name):
    spec = importlib.util.spec_from_file_location(name, HERE / fn); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
PM = _load("NBA06_포트릿_BIG모듈.py", "prt_big")
PK = _load("NBA06_유니폼_포장.py", "uni_pack")

# 템플릿 파일 이름(접두 logos~ , 끝 .big 제외) → 종류.  {id} 자리에 팀 코드
KINDS = {
    "large~{id}_l":           ("ball", "fit",  None),
    "large~{id}_jsel":        ("ball", "fit",  "alpha"),
    "large~lg_ngc~{id}_jsel": ("ball", "fit",  "alpha"),
    "pause~{id}":             ("ball", "bann", None),
    "NGCpause~{id}":          ("ball", "bann", None),
    "port_lrg~{id}":          ("ball", "bann", None),
    "overlays~{id}":          ("text", "fit",  None),
    "medium~{id}":            ("text", "fit",  None),
    "wordmark~{id}":          ("text", "fit",  None),
    "PDA~{id}_pda":           ("ball", "pda",  None),
}

def _bbox(a, thr=16):
    ys, xs = np.where(a[..., 3] > thr)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else (0, 0, a.shape[1], a.shape[0])

def _resize_premul(im, size):
    """투명 가장자리에 색이 번지지 않도록 알파 곱한 채로 줄이고/키운 뒤 되돌림"""
    a = np.asarray(im.convert("RGBA"), np.float32); al = a[..., 3:] / 255.0
    pm = Image.fromarray(np.dstack([a[..., :3] * al, a[..., 3:]]).clip(0, 255).astype(np.uint8), "RGBA")
    pm = pm.resize(size, Image.LANCZOS); b = np.asarray(pm, np.float32); al2 = b[..., 3:] / 255.0
    rgb = np.where(al2 > 0.003, b[..., :3] / np.maximum(al2, 0.003), 0)
    return Image.fromarray(np.dstack([rgb, b[..., 3:]]).clip(0, 255).astype(np.uint8), "RGBA")

def _crop_content(im):
    a = np.asarray(im.convert("RGBA")); x0, y0, x1, y1 = _bbox(a, 8); return im.convert("RGBA").crop((x0, y0, x1, y1))

def render(src, orig_rgba, mode, tweak):
    """src: 새 로고(PIL RGBA), orig_rgba: 원본 템플릿 이미지(ndarray H,W,4).  → ndarray H,W,4"""
    H, W = orig_rgba.shape[:2]; ox0, oy0, ox1, oy1 = _bbox(orig_rgba)
    bw, bh = ox1 - ox0, oy1 - oy0
    s = _crop_content(src); sw, sh = s.size
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if mode == "fit":
        k = min(bw / sw, bh / sh); nw, nh = max(1, round(sw * k)), max(1, round(sh * k))
        canvas.alpha_composite(_resize_premul(s, (nw, nh)), (ox0 + (bw - nw) // 2, oy0 + (bh - nh) // 2))
    elif mode == "bann":                       # 폭을 원본 글자 폭에 맞추고, 세로는 가운데를 잘라 사용
        k = bw / sw; nw, nh = max(1, round(sw * k)), max(1, round(sh * k))
        big = _resize_premul(s, (nw, nh)); top = (nh - H) // 2
        canvas.alpha_composite(big.crop((0, max(0, top), nw, max(0, top) + min(H, nh))), (ox0, max(0, -top)))
    elif mode == "pda":
        g = s.convert("LA").convert("RGBA")
        k = min(92 / sw, 96 / sh); nw, nh = round(sw * k), round(sh * k)
        canvas = Image.fromarray(orig_rgba.copy(), "RGBA"); canvas.alpha_composite(_resize_premul(g, (nw, nh)), (5, 11))
    out = np.asarray(canvas).copy()
    if tweak == "alpha":                        # 반투명 형: 원본의 최대 알파에 맞춤
        mx = int(orig_rgba[..., 3].max()); out[..., 3] = (out[..., 3].astype(np.float32) * mx / 255.0).round().astype(np.uint8)
    return out

# ── BIG 안의 FSH 이미지 교체 + 이름 교체(제자리, 길이 그대로) ──
def _patch(big, new_id, rgba):
    d, info = PM.parse_big(big); ents = info["entries"]
    stem = ents[0][0].rsplit(".", 1)[0]; seg = {n.rsplit(".", 1)[1]: (o, s) for n, o, s in ents}
    old_id = stem.split("_")[0]
    if len(old_id) != len(new_id): raise ValueError("팀 코드 길이가 다릅니다: %s → %s" % (old_id, new_id))
    new_stem = new_id + stem[len(old_id):]
    fo, fs = seg["fsh"]; f = bytearray(d[fo:fo + fs]); t = PK.tex_info(bytes(f), "1")
    assert t["fmt"] == 0x7D and (t["H"], t["W"]) == rgba.shape[:2], "이미지 크기/형식이 템플릿과 다릅니다"
    bgra = rgba[..., [2, 1, 0, 3]].copy(); f[t["ds"]:t["ds"] + bgra.size] = bgra.tobytes()
    out = bytearray(d); out[fo:fo + fs] = f
    eo, es = seg["ebo"]; e = bytearray(out[eo:eo + es]); pat = b"Geometry\x00\x00" + stem.encode()
    i = bytes(e).find(pat); assert i >= 0, "ebo 에서 이미지 이름을 못 찾음"
    j = i + len(b"Geometry\x00\x00"); e[j:j + len(stem)] = new_stem.encode(); out[eo:eo + es] = e
    de = info["dir_end"]; out[16:de] = bytes(out[16:de]).replace(stem.encode(), new_stem.encode())
    assert len(out) == len(d)
    return bytes(out)

def find_templates(tpl_dir):
    """폴더 안 logos~*.big 를 종류별로 찾는다. → {종류키: (경로, 템플릿ID)}"""
    res = {}
    for p in Path(tpl_dir).glob("logos~*.big"):
        body = p.stem[len("logos~"):]
        for key in KINDS:
            pre, suf = key.split("{id}")
            if body.startswith(pre) and body.endswith(suf) and len(body) > len(pre) + len(suf):
                tid = body[len(pre):len(body) - len(suf) if suf else None]
                if "~" in tid: continue                  # 'large~lg_ngc~at_jsel' 이 'large~{id}_jsel' 로 잘못 잡히지 않게
                res[key] = (p, tid); break
    return res

def build_team(code, ball_png, text_png, tpl_dir, out_dir, use_pda=False, log=print):
    tpls = find_templates(tpl_dir); ball = Image.open(ball_png).convert("RGBA") if ball_png else None
    text = Image.open(text_png).convert("RGBA") if text_png else None
    made, skipped = [], []
    for key, (srcname, mode, tweak) in KINDS.items():
        if key not in tpls: skipped.append((key, "템플릿 없음")); continue
        if key.startswith("PDA") and not use_pda: skipped.append((key, "PDA 는 기본 건너뜀")); continue
        src = ball if srcname == "ball" else text
        if src is None: skipped.append((key, "%s.png 없음" % srcname)); continue
        path, tid = tpls[key]; raw = path.read_bytes()
        d, info = PM.parse_big(raw); seg = {n.rsplit(".", 1)[1]: (o, s) for n, o, s in info["entries"]}
        fo, fs = seg["fsh"]; f = bytes(d[fo:fo + fs]); t = PK.tex_info(f, "1")
        orig = np.frombuffer(f, np.uint8, t["W"] * t["H"] * 4, t["ds"]).reshape(t["H"], t["W"], 4)[..., [2, 1, 0, 3]].copy()
        rgba = render(src, orig, mode, tweak)
        big = _patch(raw, code, rgba)
        name = "logos~" + key.format(id=code) + ".big"
        Path(out_dir).mkdir(parents=True, exist_ok=True); (Path(out_dir) / name).write_bytes(big); made.append((name, rgba))
    return made, skipped

def contact_sheet(made, path):
    from PIL import ImageDraw
    cw, ch = 270, 290; n = len(made); cols = 5; rows = (n + cols - 1) // cols
    sh = Image.new("RGB", (cols * cw, rows * ch), (255, 255, 255)); d = ImageDraw.Draw(sh)
    for i, (name, a) in enumerate(made):
        im = Image.fromarray(a, "RGBA"); w, h = im.size
        bg = Image.fromarray((((np.add.outer(np.arange(h) // 8, np.arange(w) // 8)) % 2) * 40 + 90).astype(np.uint8)).convert("RGB")
        bg.paste(im, (0, 0), im); x, y = (i % cols) * cw, (i // cols) * ch
        d.text((x + 5, y + 3), name[len("logos~"):-4], fill=(0, 0, 0)); sh.paste(bg, (x + 5, y + 20))
    sh.save(path)

def main(argv=None):
    ap = argparse.ArgumentParser(description="NBA Live 06 팀 로고 BIG 일괄 교체")
    ap.add_argument("--templates", required=True, help="logos~*.big 템플릿 폴더 (예: atla 로고 10개)")
    ap.add_argument("--teams", required=True, help="팀 폴더들의 상위 폴더: <팀코드>/ball.png, text.png")
    ap.add_argument("--out", required=True, help="출력 폴더 (원본은 건드리지 않음)")
    ap.add_argument("--pda", action="store_true", help="PDA 로고도 만듦(미검증)")
    a = ap.parse_args(argv)
    for tdir in sorted(p for p in Path(a.teams).iterdir() if p.is_dir()):
        code = tdir.name
        if len(code) != 2: print("건너뜀(폴더 이름이 2글자 팀 코드가 아님):", code); continue
        ball = tdir / "ball.png"; text = tdir / "text.png"
        if code.lower() == "xx": print("건너뜀: xx 는 예시 폴더입니다. 폴더 이름을 팀 코드(예: cl)로 바꾸세요."); continue
        made, skipped = build_team(code, ball if ball.exists() else None, text if text.exists() else None, a.templates, Path(a.out) / code, a.pda)
        if not made: print(code, "만든 파일이 없습니다. ball.png / text.png 가 있는지 확인:", "; ".join("%s(%s)" % x for x in skipped)); continue
        contact_sheet(made, Path(a.out) / code / ("미리보기_%s.png" % code))
        print(code, "만듦", len(made), "개", "| 건너뜀:", "; ".join("%s(%s)" % s for s in skipped) or "없음")

if __name__ == "__main__":
    main()
