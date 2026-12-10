# -*- coding: utf-8 -*-
"""
얼굴 BMP 그리드 시트 만들기 / 한 칸씩 다시 잘라 저장하기 (06 머리 BMP용)
  만들기: python 얼굴_그리드.py make 폴더 출력폴더 [--cols 5 --rows 5 --cell 256 --pattern "*_texture0_head_*.bmp" --no-label]
          -> 시트_01.png ... 과 시트_색인.csv (시트, 칸, 파일명, 원본크기)
  자르기: python 얼굴_그리드.py split 시트폴더 출력폴더 [--size 256]
          -> 색인 CSV대로 칸마다 이름.bmp 저장 (시트에 그린 이름표 영역은 제외하고 원본 칸만 자름)
  라벨은 칸 아래 별도 띠에 적어서 얼굴 픽셀을 덮지 않는다. 시트는 무손실 PNG.
"""
import os, sys, csv, glob, argparse
from PIL import Image, ImageDraw, ImageFont

LABEL_H = 18

def font():
    for p in ("C:/Windows/Fonts/malgun.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            try: return ImageFont.truetype(p, 12)
            except Exception: pass
    return ImageFont.load_default()

def stem(f):
    b = os.path.splitext(os.path.basename(f))[0]
    return b.split("_texture0")[0].split("_bhed")[0]

def make(a):
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.folder, a.pattern)))
    if not files: sys.exit("파일이 없습니다: " + os.path.join(a.folder, a.pattern))
    per = a.cols * a.rows; lh = 0 if a.no_label else LABEL_H; cell = a.cell
    fo = font(); idx = [["시트", "칸", "이름", "파일", "원본크기"]]
    for si in range(0, len(files), per):
        sheet = Image.new("RGB", (a.cols * cell, a.rows * (cell + lh)), (32, 32, 32)); d = ImageDraw.Draw(sheet)
        for k, f in enumerate(files[si:si + per]):
            im = Image.open(f).convert("RGB"); sz = im.size[0]
            r, c = divmod(k, a.cols); x, y = c * cell, r * (cell + lh)
            sheet.paste(im.resize((cell, cell), Image.LANCZOS) if im.size != (cell, cell) else im, (x, y))
            if lh: d.text((x + 3, y + cell + 2), stem(f), fill=(255, 255, 255), font=fo)
            idx.append([si // per + 1, k + 1, stem(f), os.path.basename(f), sz])
        sheet.save(os.path.join(a.out, f"시트_{si // per + 1:02d}.png"))
    meta = [["cols", a.cols], ["rows", a.rows], ["cell", cell], ["label_h", lh]]
    with open(os.path.join(a.out, "시트_색인.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); [w.writerow(["#"] + m) for m in meta]; w.writerows(idx)
    print(f"{len(files)}장 → 시트 {(len(files) + per - 1) // per}장 ({a.cols}x{a.rows}, 칸 {cell}px)")

def split(a):
    os.makedirs(a.out, exist_ok=True)
    meta = {}; rows = []
    for r in csv.reader(open(os.path.join(a.folder, "시트_색인.csv"), encoding="utf-8-sig")):
        if r and r[0] == "#": meta[r[1]] = int(r[2])
        elif r and r[0] != "시트": rows.append(r)
    cols, cell, lh = meta["cols"], meta["cell"], meta["label_h"]; n = 0
    for sh, k, name, fn, osz in rows:
        sheet = Image.open(os.path.join(a.folder, f"시트_{int(sh):02d}.png")).convert("RGB")
        r, c = divmod(int(k) - 1, cols); x, y = c * cell, r * (cell + lh)
        im = sheet.crop((x, y, x + cell, y + cell)); sz = a.size or int(osz)
        if im.size[0] != sz: im = im.resize((sz, sz), Image.LANCZOS)
        im.save(os.path.join(a.out, os.path.splitext(fn)[0] + ".bmp")); n += 1
    print(n, "장 저장")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make"); m.add_argument("folder"); m.add_argument("out")
    m.add_argument("--cols", type=int, default=5); m.add_argument("--rows", type=int, default=5); m.add_argument("--cell", type=int, default=256)
    m.add_argument("--pattern", default="*_texture0_head_*.bmp"); m.add_argument("--no-label", action="store_true")
    s = sp.add_parser("split"); s.add_argument("folder"); s.add_argument("out"); s.add_argument("--size", type=int, default=0)
    a = ap.parse_args(); make(a) if a.cmd == "make" else split(a)
