# -*- coding: utf-8 -*-
"""
NBA 04 → 06 얼굴 이식 보정기 (그리드 화면)
- 이식 결과를 그리드로 보고, 선수를 클릭해 크기·위치를 방향키로 고친다. 고친 값은 보정표 CSV에 저장된다.
- 그리드는 06 선수 기준. 04와 이름이 같으면 자동으로 짝, 아니면 오른쪽 '04 짝'에서 직접 지정(없는 선수는 06 원본이 어둡게 보임).
- 키: 방향키 = 얼굴 전체 1px 이동(Shift = 5px), + / - = 크기 0.01 (Shift = 0.05), 0 = 이 선수 보정 지우기, PageUp/PageDown = 페이지
- 가로크기·세로크기는 따로 조절(세로를 건드리지 않으면 가로를 따라감, +/- 키는 둘 다). 눈(간격·높이·가로크기·세로크기), 코끝높이, 입(가로·세로·크기), 이마높이, 얼굴폭(합성 범위의 가로폭)은 숫자칸으로 조절. 기준선은 06 눈·입 높이.
- 입력은 폴더 3개: 04 BMP 폴더 / 06 폴더(원본 fsh 또는 머리 BMP) / 작업·저장 폴더. 04 눈코입 측정(CSV), 06 fsh 풀기, 보정표는 자동.
  작업폴더에 04_측정결과_REV2.csv, 보정표.csv, _06머리/, BMP/, fsh/ 가 생긴다.
- 버튼: 보정표 저장 / 전체 BMP 만들기 / fsh 만들기(06 폴더가 fsh일 때)
- 좌우 따로: 왼눈·오른눈(가로·높이·크기)은 화면 기준 왼쪽·오른쪽 눈을 각각 조절(눈 짝짝이용, '눈(양쪽)' 값에 더해짐). 콧볼너비는 코끝은 그대로 두고 양쪽 콧볼만 바깥으로(+) 넓히며, 왼콧볼·오른콧볼은 한쪽만 추가 조절.
- 세부 격자: 06 원본과 이식 결과에 같은 1/16 격자(4칸마다 굵게)와 기준선(콧볼=노랑, 입꼬리=분홍, 눈 모서리=하늘, 합성 얼굴 가장자리=주황)을 겹쳐 옆면 위치를 맞춰 볼 수 있다.
- 보정표 열: 이름,크기,세로크기,가로,세로,눈간격,눈높이,눈크기,눈세로크기,코끝높이,입가로,입세로,입크기,이마높이,얼굴폭,왼눈가로,왼눈높이,왼눈크기,오른눈가로,오른눈높이,오른눈크기,콧볼너비,왼콧볼,오른콧볼,04짝 (위치 단위는 256 기준 px, 오른쪽·아래가 +, 크기류는 배율). 04짝 열만 이 화면 전용이고, 나머지는 명령줄 --adjust 와 같다.
- 합성 엔진은 NBA04to06_얼굴이식_시험.py, fsh 저장은 NBA06_얼굴_BMP를_FSH로.py 를 그대로 쓴다(같은 폴더에 두기).
Windows 10 / 파이썬 3 / tkinter, Pillow, numpy, OpenCV 만 사용.
"""
import os, sys, csv, glob, json, threading, queue, importlib.util
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
NEEDED = ["NBA04to06_얼굴이식_시험.py", "NBA06_얼굴_BMP를_FSH로.py", "NBA06_얼굴_눈코입_자동측정_REV2.py", "fsh일괄추출.py"]
def _fail(msg):
    print(msg)
    try:
        import tkinter as _tk; from tkinter import messagebox as _mb
        r = _tk.Tk(); r.withdraw(); _mb.showerror("얼굴 보정기 - 실행 못 함", msg); r.destroy()
    except Exception: pass
    try: input("엔터를 누르면 닫힙니다...")
    except Exception: pass
    sys.exit(1)
_miss = [f for f in NEEDED if not (HERE / f).exists()]
if _miss: _fail("같은 폴더에 아래 파일이 없습니다:\n  " + "\n  ".join(_miss) + "\n\n폴더: " + str(HERE))
for _m in ("numpy", "cv2", "PIL"):
    try: __import__(_m)
    except Exception as _e: _fail(f"파이썬 모듈 '{_m}' 를 불러오지 못했습니다: {_e}\n(opencv-python, numpy, pillow 설치 필요)")
def _load(fname, modname):
    spec = importlib.util.spec_from_file_location(modname, HERE / fname); m = importlib.util.module_from_spec(spec)
    sys.modules[modname] = m; spec.loader.exec_module(m); return m
T = _load("NBA04to06_얼굴이식_시험.py", "face_transfer")

DEFAULTS = dict(detail=0.8, tone_l=0.5, tone_c=0.5, max_l=18.0, max_c=9.0, refine=True, scale_all=1.12)

def prepare(d04, d06, work, cb=None):
    """폴더 3개만 받아 나머지를 자동으로 준비한다.
    - 04 측정 CSV: 작업폴더/04_측정결과_REV2.csv (없을 때만 REV2 측정기로 자동 측정. 다시 측정하려면 이 파일을 지운다)
    - 06: 폴더에 .fsh 가 있으면 머리 텍스처를 작업폴더/_06머리/ 로 자동 추출(이미 있으면 재사용). BMP 폴더도 그대로 쓸 수 있다.
    반환: (csv경로, 06 머리 BMP 폴더, fsh 폴더 또는 None, 보정표 경로)"""
    os.makedirs(work, exist_ok=True); say = cb or (lambda m: None)
    csvp = os.path.join(work, "04_측정결과_REV2.csv")
    if not os.path.exists(csvp):
        R = _load("NBA06_얼굴_눈코입_자동측정_REV2.py", "face_measure")
        files = [os.path.join(d04, f) for f in sorted(os.listdir(d04)) if f.lower().endswith(R.IMAGE_EXTS)]
        if not files: raise ValueError("04 폴더에 이미지가 없습니다: " + d04)
        casc = (R.load_cascade("haarcascade_frontalface_default.xml"), R.load_cascade("haarcascade_eye_tree_eyeglasses.xml"),
                R.load_cascade("haarcascade_mcs_nose.xml"), R.load_cascade("haarcascade_smile.xml"))
        res = []
        for i, f in enumerate(files):
            say(f"04 눈·코·입 측정 {i + 1}/{len(files)}"); res += R.analyze_folder(d04, files=[f], cascades=casc)
        R.write_csv(csvp + ".tmp", res); os.replace(csvp + ".tmp", csvp)
    fshs = sorted(glob.glob(os.path.join(d06, "*.fsh")) + glob.glob(os.path.join(d06, "*.FSH")))
    if not fshs:
        fshs = sorted(glob.glob(os.path.join(d06, "**", "*.fsh"), recursive=True))
    if fshs:
        X = _load("fsh일괄추출.py", "fsh_extract"); cache = os.path.join(work, "_06머리"); os.makedirs(cache, exist_ok=True)
        have = {f.split("_texture0")[0].lower() for f in os.listdir(cache) if "_texture0" in f}
        for i, f in enumerate(fshs):
            stem = Path(f).stem
            if stem.lower() in have: continue
            say(f"06 fsh 풀기 {i + 1}/{len(fshs)} {stem}")
            tmp = Path(cache) / "_tmp"; tmp.mkdir(exist_ok=True)
            try:
                X.parse_shpf_to_bmps(open(f, "rb").read(), stem, tmp)
                for b in tmp.glob("*.bmp"):
                    if "head" in b.name.lower(): os.replace(b, Path(cache) / b.name)
            except Exception: pass
            for b in tmp.glob("*"): b.unlink()
        return csvp, cache, os.path.dirname(fshs[0]) if len({os.path.dirname(x) for x in fshs}) == 1 else d06, os.path.join(work, "보정표.csv")
    return csvp, d06, None, os.path.join(work, "보정표.csv")

PARAMS = [("sc", "가로크기", 0.7, 1.6, 0.01, None), ("scy", "세로크기", 0.7, 1.6, 0.01, None), ("dx", "가로px", -40, 40, 1, 0.0), ("dy", "세로px", -40, 40, 1, 0.0),
          ("eye_gap", "눈간격", -20, 20, 1, 0.0), ("eye_dy", "눈높이", -20, 20, 1, 0.0), ("eye_k", "눈가로크기", 0.6, 1.8, 0.02, 1.0), ("eye_ky", "눈세로크기", 0.6, 1.8, 0.02, None),
          ("nose_dy", "코끝높이", -15, 15, 1, 0.0),
          ("mo_dx", "입가로", -20, 20, 1, 0.0), ("mo_dy", "입세로", -20, 20, 1, 0.0), ("mo_k", "입크기", 0.6, 1.8, 0.02, 1.0),
          ("fore_dy", "이마높이", -30, 30, 1, 0.0), ("mask_w", "얼굴폭", 0.8, 1.3, 0.02, 1.0),
          ("eyeL_dx", "왼눈가로", -15, 15, 1, 0.0), ("eyeL_dy", "왼눈높이", -15, 15, 1, 0.0), ("eyeL_k", "왼눈크기", 0.6, 1.8, 0.02, 1.0),
          ("eyeR_dx", "오른눈가로", -15, 15, 1, 0.0), ("eyeR_dy", "오른눈높이", -15, 15, 1, 0.0), ("eyeR_k", "오른눈크기", 0.6, 1.8, 0.02, 1.0),
          ("nose_w", "콧볼너비", -10, 20, 1, 0.0), ("noseL_w", "왼콧볼", -10, 20, 1, 0.0), ("noseR_w", "오른콧볼", -10, 20, 1, 0.0)]
TABLE_COLS = ["이름", "크기", "세로크기", "가로", "세로", "눈간격", "눈높이", "눈크기", "눈세로크기", "코끝높이", "입가로", "입세로", "입크기", "이마높이", "얼굴폭", "왼눈가로", "왼눈높이", "왼눈크기", "오른눈가로", "오른눈높이", "오른눈크기", "콧볼너비", "왼콧볼", "오른콧볼", "04짝"]
KEYS = ["sc", "scy", "dx", "dy", "eye_gap", "eye_dy", "eye_k", "eye_ky", "nose_dy", "mo_dx", "mo_dy", "mo_k", "fore_dy", "mask_w", "eyeL_dx", "eyeL_dy", "eyeL_k", "eyeR_dx", "eyeR_dy", "eyeR_k", "nose_w", "noseL_w", "noseR_w"]

def lev(a, b):
    import difflib; return 1 - difflib.SequenceMatcher(None, a, b).ratio()

class Engine:
    """화면 없이도 쓰는 계산부. 기준은 06 선수 목록: 각 06 선수에 04 얼굴 하나를 짝지어(이름이 같으면 자동, 아니면 직접 지정) 합성한다.
    짝이 없는 06 선수는 06 원본을 그대로 보여 준다."""
    def __init__(self, d04, d06, csv04, table=None, **opts):
        self.o = dict(DEFAULTS); self.o.update(opts); self.table = table
        self.rows = {r["file"].split("_bhed")[0].lower(): r for r in csv.DictReader(open(csv04, encoding="utf-8-sig"))}
        self.f4 = {os.path.basename(f).split("_bhed")[0].lower(): f for f in glob.glob(os.path.join(d04, "*.bmp"))}
        self.f6 = {os.path.basename(f).split("_texture0")[0].lower(): f for f in glob.glob(os.path.join(d06, "*.bmp"))}
        self.names = sorted(self.f6)                                   # 그리드는 06 기준
        self.pair = {n: (n if n in self.f4 and n in self.rows else None) for n in self.names}   # 06 이름 → 04 이름
        self.adj = {}; self.cache = {}; self._target = None
        if table and os.path.exists(table): self.load_table(table)

    # ── 보정표
    def load_table(self, path):
        for r in csv.DictReader(open(path, encoding="utf-8-sig")):
            k = (r.get("이름") or "").strip().lower()
            if not k or k not in self.f6: continue
            a = self.default()
            for col, key in zip(TABLE_COLS[1:-1], KEYS):
                if (r.get(col) or "").strip():
                    try: a[key] = float(r[col])
                    except ValueError: pass
            if (r.get("04짝") or "").strip():
                q = r["04짝"].strip().lower(); self.pair[k] = q if q in self.f4 and q in self.rows else (None if q in ("-", "없음") else self.pair[k])
            self.adj[k] = a

    def default(self):
        d = {k: dv for k, _, _, _, _, dv in PARAMS}; d["sc"] = self.o["scale_all"]; d["scy"] = None; return d       # scy·eye_ky 가 None 이면 각각 가로 크기(sc)·눈 가로크기(eye_k)를 따라감

    def save_table(self, path=None):
        path = path or self.table
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(TABLE_COLS)
            for k in self.names:
                a = self.get(k); auto = k if k in self.f4 and k in self.rows else None
                if not self.edited(k) and self.pair[k] == auto: continue
                w.writerow([k] + [("" if a[x] is None else (f"{a[x]:.3f}" if x in ("sc", "scy", "eye_k", "eye_ky", "mo_k", "mask_w", "eyeL_k", "eyeR_k") else f"{a[x]:g}")) for x in KEYS] + [self.pair[k] or "-"])

    def get(self, n): d = self.default(); d.update(self.adj.get(n, {})); return d
    def edited(self, n):
        a, d = self.get(n), self.default()
        if a["scy"] is not None and abs(a["scy"] - d["sc"]) > 1e-9: return True
        if a["eye_ky"] is not None and abs(a["eye_ky"] - a["eye_k"]) > 1e-9: return True
        return any(abs(a[k] - d[k]) > 1e-9 for k in KEYS if k not in ("scy", "eye_ky"))
    def set(self, n, **kw):
        a = self.get(n); a.update({k: (None if v is None else float(v)) for k, v in kw.items()}); a["sc"] = round(a["sc"], 3)
        for k in ("scy", "eye_ky"):
            if a[k] is not None: a[k] = round(a[k], 3)
        self.adj[n] = a; self.cache.pop(n, None)
    def set_pair(self, n, q): self.pair[n] = q; self.cache.pop(n, None)
    def reset(self, n): self.adj.pop(n, None); self.cache.pop(n, None)
    def set_global(self, **kw): self.o.update(kw); self.cache.clear(); self._target = None
    def paired_names(self): return [n for n in self.names if self.pair[n]]
    def candidates(self, n):
        return sorted(self.f4, key=lambda q: (lev(n, q), q))[:40]

    def target(self):
        if self._target is None:
            t6 = []
            for p6 in self.f6.values():
                im = T.load(p6, 256); sm = T.skin_mask(im, 256); c = sm.copy()
                c[:int(.30 * 256)] = 0; c[int(.80 * 256):] = 0; c[:, :int(.30 * 256)] = 0; c[:, int(.70 * 256):] = 0
                if c.sum() > 50: t6.append(T.wmean(T.lab(im), c))
            self._target = np.median(np.array(t6), axis=0)
        return self._target

    def base06(self, n):
        S = Image.open(self.f6[n]).size[0]; return S, T.load(self.f6[n], S)

    def original(self, n): S, b = self.base06(n); return b

    def render(self, n):
        """톤까지 조정한 결과(RGB uint8, 06 바탕 크기). 짝이 없으면 06 원본."""
        q = self.pair.get(n)
        if not q: return self.original(n)
        if n in self.cache: return self.cache[n]
        S, base = self.base06(n); img4 = T.load(self.f4[q], S); a = self.get(n); o = self.o
        ex = {k: a[k] for k in ("eye_gap", "eye_dy", "eye_k", "eye_ky", "nose_dy", "mo_dx", "mo_dy", "mo_k", "fore_dy", "mask_w", "eyeL_dx", "eyeL_dy", "eyeL_k", "eyeR_dx", "eyeR_dy", "eyeR_k", "nose_w", "noseL_w", "noseR_w")}
        out, fm = T.compose(img4, base, self.rows[q], S, o["detail"], o["refine"], (a["sc"], a["sc"] if a["scy"] is None else a["scy"]), a["dx"], a["dy"], ex)
        t, _ = T.tone(out, self.target(), o["tone_l"], o["tone_c"], o["max_l"], o["max_c"], S)
        self.cache[n] = t; return t

    def export_bmp(self, outdir, names=None, cb=None):
        os.makedirs(outdir, exist_ok=True); names = names or self.paired_names(); done = []
        for i, n in enumerate(names):
            p = os.path.join(outdir, f"{n}_06배치_톤조정.bmp"); Image.fromarray(self.render(n)).save(p); done.append(p)
            if cb: cb(i + 1, len(names), n)
        return done

    def export_fsh(self, fsh_dir, bmp_dir, out_dir, names=None, cb=None):
        P = _load("NBA06_얼굴_BMP를_FSH로.py", "fsh_pack")
        os.makedirs(out_dir, exist_ok=True); fshs = {Path(f).stem.lower(): f for f in glob.glob(os.path.join(fsh_dir, "*.fsh"))}
        names = [n for n in (names or self.paired_names()) if n in fshs]; ok = 0; fail = []
        for i, n in enumerate(names):
            try:
                new, _ = P.pack_one(open(fshs[n], "rb").read(), os.path.join(bmp_dir, f"{n}_06배치_톤조정.bmp"))
                open(os.path.join(out_dir, os.path.basename(fshs[n])), "wb").write(new); ok += 1
            except Exception as e: fail.append((n, str(e)))
            if cb: cb(i + 1, len(names), n)
        return ok, fail

# ───────────────────────── 화면 ─────────────────────────
def run_gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    try: from PIL import ImageTk
    except Exception: sys.exit("Pillow ImageTk 가 필요합니다.")
    CELL, COLS, ROWS, LAB = 120, 5, 5, 16
    PREV = 384

    class App:
        def __init__(s, root):
            s.root = root; root.title("NBA 04→06 얼굴 보정기"); root.geometry("1340x760")
            s.eng = None; s.sel = None; s.page = 0; s.q = queue.Queue(); s.busy = False; s.imgs = []; s.cfg_path = HERE / "얼굴보정기_설정.json"
            s.v = {k: tk.StringVar() for k in ("d04", "d06", "out")}; s.fshdir = None
            cfg = {}
            try: cfg = json.load(open(s.cfg_path, encoding="utf-8"))
            except Exception: pass
            for k, var in s.v.items(): var.set(cfg.get(k, ""))
            s.pv = {k: tk.StringVar(value="") for k in KEYS}; s.vpair = tk.StringVar(value=""); s.vguide = tk.BooleanVar(value=True); s.vgrid = tk.BooleanVar(value=True); s._sync = False
            s.vglob = tk.StringVar(value=str(DEFAULTS["scale_all"])); s.vref = tk.BooleanVar(value=True)
            s.status = tk.StringVar(value="폴더를 지정하고 [불러오기]를 누르세요.")
            s._ui(); root.after(100, s._poll); root.bind("<Key>", s.on_key)

        def _ui(s):
            top = ttk.Frame(s.root); top.pack(fill="x", padx=8, pady=4)
            rows = [("04 BMP 폴더", "d04", "dir"), ("06 폴더 (fsh 또는 머리 BMP)", "d06", "dir"), ("작업·저장 폴더 (CSV·보정표·결과가 여기에)", "out", "dir")]
            for i, (lab, k, kind) in enumerate(rows):
                ttk.Label(top, text=lab, width=36).grid(row=i, column=0, sticky="w")
                ttk.Entry(top, textvariable=s.v[k], width=70).grid(row=i, column=1)
                ttk.Button(top, text="…", width=3, command=lambda k=k, kind=kind: s.pick(k, kind)).grid(row=i, column=2, padx=(2, 12))
            bar = ttk.Frame(s.root); bar.pack(fill="x", padx=8)
            ttk.Button(bar, text="불러오기", command=s.load).pack(side="left")
            ttk.Label(bar, text="  전체 크기").pack(side="left"); ttk.Spinbox(bar, from_=0.8, to=1.4, increment=0.01, width=6, textvariable=s.vglob, command=s.glob_changed).pack(side="left")
            ttk.Checkbutton(bar, text="윤곽 위치 자동보정", variable=s.vref, command=s.glob_changed).pack(side="left", padx=8)
            ttk.Button(bar, text="보정표 저장", command=s.save_table).pack(side="right", padx=2)
            ttk.Button(bar, text="fsh 만들기", command=s.do_fsh).pack(side="right", padx=2)
            ttk.Button(bar, text="전체 BMP 만들기", command=s.do_bmp).pack(side="right", padx=2)
            ttk.Label(s.root, textvariable=s.status, foreground="#0050c0", font=("", 10, "bold"), wraplength=1300, justify="left").pack(fill="x", padx=8, pady=3)
            main = ttk.Frame(s.root); main.pack(fill="both", expand=True, padx=8, pady=4)
            left = ttk.Frame(main); left.pack(side="left")
            s.cv = tk.Canvas(left, width=COLS * CELL, height=ROWS * (CELL + LAB), bg="#222"); s.cv.pack()
            s.cv.bind("<Button-1>", s.on_click); s.cv.bind("<MouseWheel>", lambda e: s.goto(s.page + (1 if e.delta < 0 else -1)))
            nav = ttk.Frame(left); nav.pack(fill="x")
            ttk.Button(nav, text="◀", width=4, command=lambda: s.goto(s.page - 1)).pack(side="left"); s.lpage = ttk.Label(nav, text="-"); s.lpage.pack(side="left", padx=8)
            ttk.Button(nav, text="▶", width=4, command=lambda: s.goto(s.page + 1)).pack(side="left")
            right = ttk.Frame(main); right.pack(side="left", padx=12, fill="y")
            pv = ttk.Frame(right); pv.pack()
            f1 = ttk.LabelFrame(pv, text="이식 결과"); f1.pack(side="left"); f2 = ttk.LabelFrame(pv, text="06 원본"); f2.pack(side="left", padx=6)
            s.lb1 = ttk.Label(f1); s.lb1.pack(); s.lb2 = ttk.Label(f2); s.lb2.pack()
            ctl = ttk.Frame(right); ctl.pack(fill="x", pady=6)
            s.lname = ttk.Label(ctl, text="(선수 선택)", font=("", 12, "bold")); s.lname.grid(row=0, column=0, columnspan=8, sticky="w")
            ttk.Label(ctl, text="04 짝").grid(row=1, column=0, sticky="e"); s.cpair = ttk.Combobox(ctl, textvariable=s.vpair, width=24); s.cpair.grid(row=1, column=1, columnspan=3, sticky="w")
            s.cpair.bind("<<ComboboxSelected>>", lambda e: s.pair_changed()); s.cpair.bind("<Return>", lambda e: s.pair_changed())
            ttk.Checkbutton(ctl, text="기준선(06 눈·코·입 높이)", variable=s.vguide, command=s.show).grid(row=1, column=4, columnspan=3, sticky="w", padx=8)
            ttk.Checkbutton(ctl, text="세부 격자(옆 맞춤용)", variable=s.vgrid, command=s.show).grid(row=1, column=7, columnspan=3, sticky="w")
            groups = [("전체", ("sc", "scy", "dx", "dy")), ("눈(양쪽)", ("eye_gap", "eye_dy", "eye_k", "eye_ky")),
                      ("왼눈(화면 왼쪽)", ("eyeL_dx", "eyeL_dy", "eyeL_k")), ("오른눈(화면 오른쪽)", ("eyeR_dx", "eyeR_dy", "eyeR_k")),
                      ("코", ("nose_dy", "nose_w", "noseL_w", "noseR_w")), ("입", ("mo_dx", "mo_dy", "mo_k")), ("이마·폭", ("fore_dy", "mask_w"))]
            P = {k: (lab, a, b, inc) for k, lab, a, b, inc, _ in PARAMS}
            for gi, (gname, ks) in enumerate(groups):
                ttk.Label(ctl, text=gname, font=("", 9, "bold")).grid(row=2 + gi, column=0, sticky="e", padx=(0, 6), pady=2)
                for j, k in enumerate(ks):
                    lab, a, b, inc = P[k]; ttk.Label(ctl, text=lab).grid(row=2 + gi, column=1 + j * 2, sticky="e", padx=(8, 2))
                    sp = ttk.Spinbox(ctl, from_=a, to=b, increment=inc, width=6, textvariable=s.pv[k], command=s.spin_changed); sp.grid(row=2 + gi, column=2 + j * 2)
                    sp.bind("<Return>", lambda e: s.spin_changed())
            ttk.Button(ctl, text="이 선수 초기화(0)", command=s.reset_sel).grid(row=2 + len(groups), column=0, columnspan=4, pady=6, sticky="w")
            ttk.Label(right, text="방향키 1px (Shift 5px) 전체 이동 · +/- 크기 0.01 (Shift 0.05) · 0 초기화 · PageUp/Down 페이지 · 눈·입·이마는 숫자칸(화살표/휠/직접 입력)", foreground="#555").pack(anchor="w")

        def pick(s, k, kind):
            p = filedialog.askdirectory() if kind == "dir" else (filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("모두", "*.*")]) if kind == "file" else filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")]))
            if p: s.v[k].set(p)

        def load(s):
            s.status.set("불러오기 시작...")
            v = {k: s.v[k].get().strip() for k in s.v}
            if not all(v.values()): return messagebox.showwarning("확인", "04 폴더, 06 폴더, 작업 폴더 3개를 지정하세요.")
            if s.busy: return messagebox.showinfo("작업 중", "아직 이전 작업이 진행 중입니다. 위 파란 글씨의 진행 상황을 보세요.")
            s.busy = True; s.status.set("준비 중... (처음엔 04 측정과 06 fsh 풀기 때문에 1~2분 걸릴 수 있어요)")
            gs, ref = float(s.vglob.get()), s.vref.get()
            def run():
                try:
                    csvp, d06, fsh, table = prepare(v["d04"], v["d06"], v["out"], lambda m: s.q.put(("p", m)))
                    eng = Engine(v["d04"], d06, csvp, table, scale_all=gs, refine=ref)
                    if not eng.names:
                        raise ValueError(f"06 머리 BMP를 못 찾았습니다(06 폴더: {v['d06']}). fsh 폴더라면 머리 텍스처(head)가 있는 fsh여야 합니다.")
                    if not eng.paired_names():
                        raise ValueError(f"04와 이름이 같은 06 선수가 없습니다.\n04 이미지 {len(eng.f4)}장(예: {list(eng.f4)[:3]}), 06 머리 BMP {len(eng.f6)}장(예: {list(eng.f6)[:3]}), 측정 CSV {len(eng.rows)}행.\n04 파일명은 '이름_bhed_...bmp' 형태여야 합니다. (짝은 화면에서 직접 지정할 수도 있습니다.)")
                    eng.target()
                    s.q.put(("loaded", (eng, fsh, v)))
                except Exception as e:
                    import traceback; traceback.print_exc(); s.q.put(("err", f"{type(e).__name__}: {e}"))
            threading.Thread(target=run, daemon=True).start()

        def after_load(s, eng, fsh, v):
            s.eng, s.fshdir = eng, fsh
            try: json.dump(v, open(s.cfg_path, "w", encoding="utf-8"), ensure_ascii=False)
            except Exception: pass
            s.sel = eng.names[0] if eng.names else None; s.page = 0; s.draw(); s.show()
            s.status.set(f"06 선수 {len(eng.names)}명 중 04 짝 있음 {len(eng.paired_names())}명 (이름 같은 것은 자동, 나머지는 '04 짝'에서 직접 지정)." + (" fsh 만들기 가능." if fsh else " (06이 BMP 폴더라 fsh 만들기는 못 씁니다.)") + " 칸을 클릭해 고르세요.")

        def glob_changed(s):
            if not s.eng: return
            try: s.eng.set_global(scale_all=float(s.vglob.get()), refine=s.vref.get())
            except ValueError: return
            s.draw(); s.show()

        def goto(s, p):
            if not s.eng: return
            n = max(1, (len(s.eng.names) + COLS * ROWS - 1) // (COLS * ROWS)); s.page = max(0, min(n - 1, p)); s.draw()

        def draw(s):
            s.cv.delete("all"); s.imgs = []
            if not s.eng: return
            per = COLS * ROWS; ns = s.eng.names[s.page * per:(s.page + 1) * per]
            for k, n in enumerate(ns):
                r, c = divmod(k, COLS); x, y = c * CELL, r * (CELL + LAB)
                im = Image.fromarray(s.eng.render(n)).resize((CELL, CELL), Image.LANCZOS)
                if not s.eng.pair[n]: im = Image.fromarray((np.asarray(im, np.float32) * 0.55).astype(np.uint8))
                ph = ImageTk.PhotoImage(im); s.imgs.append(ph)
                s.cv.create_image(x, y, anchor="nw", image=ph)
                col = "#ffa500" if s.eng.edited(n) else ("#ddd" if s.eng.pair[n] else "#777")
                s.cv.create_text(x + 3, y + CELL + 1, anchor="nw", text=n + (" *" if s.eng.edited(n) else "") + ("" if s.eng.pair[n] else " (04없음)"), fill=col, font=("", 8))
                if n == s.sel: s.cv.create_rectangle(x + 1, y + 1, x + CELL - 1, y + CELL - 1, outline="#00e0ff", width=3)
            tot = max(1, (len(s.eng.names) + per - 1) // per); s.lpage.config(text=f"{s.page + 1} / {tot}")

        def on_click(s, e):
            if not s.eng: return
            c, r = e.x // CELL, e.y // (CELL + LAB); k = s.page * COLS * ROWS + r * COLS + c
            if 0 <= c < COLS and 0 <= r < ROWS and k < len(s.eng.names): s.sel = s.eng.names[k]; s.sync(); s.draw(); s.show(); s.cv.focus_set()

        def sync(s):
            a = s.eng.get(s.sel); s._sync = True
            a["scy"] = a["sc"] if a["scy"] is None else a["scy"]; a["eye_ky"] = a["eye_k"] if a["eye_ky"] is None else a["eye_ky"]
            for k in KEYS: s.pv[k].set(f"{a[k]:.2f}" if k in ("sc", "scy", "eye_k", "eye_ky", "mo_k", "mask_w", "eyeL_k", "eyeR_k") else f"{a[k]:g}")
            s.cpair.configure(values=["(없음)"] + s.eng.candidates(s.sel)); s.vpair.set(s.eng.pair[s.sel] or "(없음)"); s._sync = False

        def guides(s, im):
            from PIL import ImageDraw
            im = im.copy(); d = ImageDraw.Draw(im); W = im.size[0]
            if s.vguide.get():
                for key, y in (("눈", T.STD06["le"][1]), ("입", T.STD06["mo"][1])): d.line([(0, y * W), (W, y * W)], fill=(0, 200, 0), width=1)
                d.line([(W / 2, 0), (W / 2, W)], fill=(0, 200, 0), width=1)
                for k in ("le", "re"): d.line([(T.STD06[k][0] * W, 0.34 * W), (T.STD06[k][0] * W, 0.46 * W)], fill=(0, 200, 0), width=1)
            if s.vgrid.get():
                for i in range(1, 16):                       # 1/16 간격 격자 (4칸마다 굵게). 두 그림 같은 위치라 좌우를 나란히 비교할 수 있다
                    c = (255, 255, 255) if i % 4 == 0 else (150, 150, 150); t = i * W / 16
                    d.line([(t, 0), (t, W)], fill=c, width=1); d.line([(0, t), (W, t)], fill=c, width=1)
                nx, ny = T.STD06["nose"]; ex = T.STD06["le"][0]
                for x in (nx - T.WING_DX, nx + T.WING_DX): d.line([(x * W, (ny - .04) * W), (x * W, (ny + .04) * W)], fill=(255, 220, 0), width=2)        # 콧볼 기준(노랑)
                for x in (0.5 - 0.27, 0.5 + 0.27): d.line([(x * W, .25 * W), (x * W, .80 * W)], fill=(255, 120, 0), width=1)                           # 합성 얼굴 가장자리(주황)
                mx, my = T.STD06["mo"]
                for x in (mx - .075, mx + .075): d.line([(x * W, (my - .03) * W), (x * W, (my + .03) * W)], fill=(255, 0, 160), width=2)               # 입꼬리 기준(분홍)
                for k in ("le", "re"):
                    x, y = T.STD06[k]
                    for dx in (-.05, .05): d.line([((x + dx) * W, (y - .03) * W), ((x + dx) * W, (y + .03) * W)], fill=(0, 220, 255), width=2)        # 눈 안/바깥 모서리 기준(하늘)
            return im

        def show(s):
            if not (s.eng and s.sel): return
            n = s.sel; s.sync(); s.lname.config(text=n + ("  (보정함)" if s.eng.edited(n) else "") + ("" if s.eng.pair[n] else "  (04 짝 없음 - 06 원본)"))
            a = Image.fromarray(s.eng.render(n)).resize((PREV, PREV), Image.LANCZOS); b = Image.open(s.eng.f6[n]).convert("RGB").resize((PREV, PREV), Image.LANCZOS)
            if s.vguide.get() or s.vgrid.get(): a, b = s.guides(a), s.guides(b)
            s.p1, s.p2 = ImageTk.PhotoImage(a), ImageTk.PhotoImage(b); s.lb1.config(image=s.p1); s.lb2.config(image=s.p2)

        def _save_redraw(s):
            if s.eng.table: s.eng.save_table()
            s.draw(); s.show()

        def change(s, sc=None, dx=None, dy=None):
            if not (s.eng and s.sel): return
            a = s.eng.get(s.sel); kw = {}
            if sc is not None:
                kw["sc"] = a["sc"] + sc
                if a["scy"] is not None: kw["scy"] = a["scy"] + sc
            if dx is not None: kw["dx"] = a["dx"] + dx
            if dy is not None: kw["dy"] = a["dy"] + dy
            s.eng.set(s.sel, **kw); s._save_redraw()

        def spin_changed(s):
            if not (s.eng and s.sel) or s._sync: return
            try: vals = {k: float(s.pv[k].get()) for k in KEYS}
            except ValueError: return
            if abs(vals["scy"] - vals["sc"]) < 1e-9: vals["scy"] = None        # 같으면 가로 크기를 따라가게 둠
            if abs(vals["eye_ky"] - vals["eye_k"]) < 1e-9: vals["eye_ky"] = None
            s.eng.set(s.sel, **vals)
            s._save_redraw()

        def pair_changed(s):
            if not (s.eng and s.sel) or s._sync: return
            q = s.vpair.get().strip().lower(); q = None if q in ("", "(없음)", "-") else q
            if q and not (q in s.eng.f4 and q in s.eng.rows): return s.status.set(f"04 '{q}' 이(가) 없습니다. 목록에서 고르세요.")
            s.eng.set_pair(s.sel, q); s._save_redraw()

        def reset_sel(s):
            if s.eng and s.sel: s.eng.reset(s.sel); s._save_redraw()

        def on_key(s, e):
            if not s.eng or isinstance(s.root.focus_get(), (ttk.Entry, ttk.Spinbox, ttk.Combobox, tk.Entry)): return
            sh = bool(e.state & 1); st = 5 if sh else 1; k = e.keysym
            if k == "Left": s.change(dx=-st)
            elif k == "Right": s.change(dx=st)
            elif k == "Up": s.change(dy=-st)
            elif k == "Down": s.change(dy=st)
            elif k in ("plus", "equal", "KP_Add"): s.change(sc=0.05 if sh else 0.01)
            elif k in ("minus", "KP_Subtract", "underscore"): s.change(sc=-0.05 if sh else -0.01)
            elif k in ("0", "KP_0"): s.reset_sel()
            elif k == "Prior": s.goto(s.page - 1)
            elif k == "Next": s.goto(s.page + 1)

        def save_table(s):
            if not s.eng: return
            s.eng.save_table(); s.status.set("보정표 저장: " + s.eng.table)

        def _job(s, fn):
            if s.busy: return
            s.busy = True
            def run():
                try: s.q.put(("done", fn(lambda i, n, nm: s.q.put(("p", f"{i}/{n} {nm}")))))
                except Exception as e: s.q.put(("err", str(e)))
            threading.Thread(target=run, daemon=True).start()

        def do_bmp(s):
            if not s.eng: return messagebox.showwarning("확인", "먼저 불러오기를 하세요.")
            out = os.path.join(s.v["out"].get().strip(), "BMP"); s._job(lambda cb: f"BMP {len(s.eng.export_bmp(out, cb=cb))}장 저장: {out}")

        def do_fsh(s):
            if not s.eng: return messagebox.showwarning("확인", "먼저 불러오기를 하세요.")
            if not s.fshdir: return messagebox.showwarning("확인", "06 폴더가 BMP 폴더라서 fsh를 못 만듭니다. 06 폴더에 원본 fsh가 있어야 합니다.")
            base, fs = s.v["out"].get().strip(), s.fshdir; bm, fo = os.path.join(base, "BMP"), os.path.join(base, "fsh")
            def job(cb):
                s.eng.export_bmp(bm); ok, fail = s.eng.export_fsh(fs, bm, fo, cb=cb)
                return f"fsh {ok}개 저장: {fo}" + (f" / 실패 {len(fail)}: {fail[:3]}" if fail else "")
            s._job(job)

        def _poll(s):
            try:
                while True:
                    k, m = s.q.get_nowait()
                    if k == "p": s.status.set("작업 중 " + m)
                    elif k == "loaded": s.busy = False; s.after_load(*m)
                    else:
                        s.busy = False; s.status.set(m if k == "done" else "오류: " + m)
                        if k == "err": messagebox.showerror("오류", m)
            except queue.Empty: pass
            s.root.after(150, s._poll)

    root = tk.Tk(); App(root); root.mainloop()

if __name__ == "__main__":
    run_gui()
