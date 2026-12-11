# -*- coding: utf-8 -*-
"""
NBA 04 → 06 얼굴 이식 보정기 (그리드 화면)
- 이식 결과를 그리드로 보고, 선수를 클릭해 크기·위치를 방향키로 고친다. 고친 값은 보정표 CSV에 저장된다.
- 키: 방향키 = 1px 이동(Shift = 5px), + / - = 크기 0.01 (Shift = 0.05), 0 = 이 선수 보정 지우기, PageUp/PageDown = 페이지
- 버튼: 보정표 저장 / 전체 BMP 만들기 / fsh 만들기(원본 06 fsh 폴더 지정 시)
- 보정표 형식(명령줄 NBA04to06_얼굴이식_시험.py --adjust 와 같음): 이름,크기,가로,세로  (가로·세로는 256 기준 px, 오른쪽·아래가 +)
- 합성 엔진은 NBA04to06_얼굴이식_시험.py, fsh 저장은 NBA06_얼굴_BMP를_FSH로.py 를 그대로 쓴다(같은 폴더에 두기).
Windows 10 / 파이썬 3 / tkinter, Pillow, numpy, OpenCV 만 사용.
"""
import os, sys, csv, glob, json, threading, queue, importlib.util
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
NEEDED = ["NBA04to06_얼굴이식_시험.py", "NBA06_얼굴_BMP를_FSH로.py", "fsh일괄추출.py"]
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

class Engine:
    """화면 없이도 쓰는 계산부: 선수별 합성·톤 조정·보정표·저장."""
    def __init__(self, d04, d06, csv04, table=None, **opts):
        self.o = dict(DEFAULTS); self.o.update(opts); self.table = table
        self.rows = {r["file"].split("_bhed")[0].lower(): r for r in csv.DictReader(open(csv04, encoding="utf-8-sig"))}
        self.f4 = {os.path.basename(f).split("_bhed")[0].lower(): f for f in glob.glob(os.path.join(d04, "*.bmp"))}
        self.f6 = {os.path.basename(f).split("_texture0")[0].lower(): f for f in glob.glob(os.path.join(d06, "*.bmp"))}
        self.names = sorted(set(self.f4) & set(self.f6) & set(self.rows))
        self.adj = {}; self.cache = {}; self._target = None
        if table and os.path.exists(table): self.load_table(table)

    def load_table(self, path):
        for r in csv.DictReader(open(path, encoding="utf-8-sig")):
            k = (r.get("이름") or "").strip().lower()
            if not k: continue
            sc = float(r["크기"]) if (r.get("크기") or "").strip() else self.o["scale_all"]
            self.adj[k] = [sc, float(r.get("가로") or 0), float(r.get("세로") or 0)]

    def save_table(self, path=None):
        path = path or self.table
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(["이름", "크기", "가로", "세로"])
            for k in sorted(self.adj):
                a = self.adj[k]
                if abs(a[0] - self.o["scale_all"]) < 1e-9 and a[1] == 0 and a[2] == 0: continue
                w.writerow([k, f"{a[0]:.3f}", f"{a[1]:g}", f"{a[2]:g}"])

    def get(self, n): return list(self.adj.get(n, [self.o["scale_all"], 0.0, 0.0]))
    def edited(self, n): a = self.get(n); return abs(a[0] - self.o["scale_all"]) > 1e-9 or a[1] != 0 or a[2] != 0
    def set(self, n, sc=None, dx=None, dy=None):
        a = self.get(n)
        if sc is not None: a[0] = round(float(sc), 3)
        if dx is not None: a[1] = float(dx)
        if dy is not None: a[2] = float(dy)
        self.adj[n] = a; self.cache.pop(n, None)
    def reset(self, n): self.adj.pop(n, None); self.cache.pop(n, None)
    def set_global(self, **kw):
        self.o.update(kw); self.cache.clear(); self._target = None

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

    def render(self, n):
        """톤까지 조정한 결과(RGB uint8, 06 바탕 크기)"""
        if n in self.cache: return self.cache[n]
        S, base = self.base06(n); img4 = T.load(self.f4[n], S); sc, dx, dy = self.get(n); o = self.o
        out, fm = T.compose(img4, base, self.rows[n], S, o["detail"], o["refine"], sc, dx, dy)
        t, _ = T.tone(out, self.target(), o["tone_l"], o["tone_c"], o["max_l"], o["max_c"], S)
        self.cache[n] = t; return t

    def export_bmp(self, outdir, names=None, cb=None):
        os.makedirs(outdir, exist_ok=True); names = names or self.names; done = []
        for i, n in enumerate(names):
            p = os.path.join(outdir, f"{n}_06배치_톤조정.bmp"); Image.fromarray(self.render(n)).save(p); done.append(p)
            if cb: cb(i + 1, len(names), n)
        return done

    def export_fsh(self, fsh_dir, bmp_dir, out_dir, names=None, cb=None):
        P = _load("NBA06_얼굴_BMP를_FSH로.py", "fsh_pack")
        os.makedirs(out_dir, exist_ok=True); fshs = {Path(f).stem.lower(): f for f in glob.glob(os.path.join(fsh_dir, "*.fsh"))}
        names = [n for n in (names or self.names) if n in fshs]; ok = 0; fail = []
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
            s.root = root; root.title("NBA 04→06 얼굴 보정기"); root.geometry("1380x860")
            s.eng = None; s.sel = None; s.page = 0; s.q = queue.Queue(); s.busy = False; s.imgs = []; s.cfg_path = HERE / "얼굴보정기_설정.json"
            s.v = {k: tk.StringVar() for k in ("d04", "d06", "csv", "table", "out", "fsh")}
            cfg = {}
            try: cfg = json.load(open(s.cfg_path, encoding="utf-8"))
            except Exception: pass
            for k, var in s.v.items(): var.set(cfg.get(k, ""))
            s.vsc, s.vdx, s.vdy = tk.StringVar(value="1.12"), tk.StringVar(value="0"), tk.StringVar(value="0")
            s.vglob = tk.StringVar(value=str(DEFAULTS["scale_all"])); s.vref = tk.BooleanVar(value=True)
            s.status = tk.StringVar(value="폴더를 지정하고 [불러오기]를 누르세요.")
            s._ui(); root.after(100, s._poll); root.bind("<Key>", s.on_key)

        def _ui(s):
            top = ttk.Frame(s.root); top.pack(fill="x", padx=8, pady=4)
            rows = [("04 BMP 폴더", "d04", "dir"), ("06 머리 BMP 폴더", "d06", "dir"), ("04 측정결과 CSV(REV2)", "csv", "file"),
                    ("보정표 CSV (없으면 새로)", "table", "save"), ("저장 폴더", "out", "dir"), ("06 원본 fsh 폴더(선택)", "fsh", "dir")]
            for i, (lab, k, kind) in enumerate(rows):
                ttk.Label(top, text=lab, width=22).grid(row=i // 2, column=(i % 2) * 3, sticky="w")
                ttk.Entry(top, textvariable=s.v[k], width=42).grid(row=i // 2, column=(i % 2) * 3 + 1)
                ttk.Button(top, text="…", width=3, command=lambda k=k, kind=kind: s.pick(k, kind)).grid(row=i // 2, column=(i % 2) * 3 + 2, padx=(2, 12))
            bar = ttk.Frame(s.root); bar.pack(fill="x", padx=8)
            ttk.Button(bar, text="불러오기", command=s.load).pack(side="left")
            ttk.Label(bar, text="  전체 크기").pack(side="left"); ttk.Spinbox(bar, from_=0.8, to=1.4, increment=0.01, width=6, textvariable=s.vglob, command=s.glob_changed).pack(side="left")
            ttk.Checkbutton(bar, text="윤곽 위치 자동보정", variable=s.vref, command=s.glob_changed).pack(side="left", padx=8)
            ttk.Button(bar, text="보정표 저장", command=s.save_table).pack(side="right", padx=2)
            ttk.Button(bar, text="fsh 만들기", command=s.do_fsh).pack(side="right", padx=2)
            ttk.Button(bar, text="전체 BMP 만들기", command=s.do_bmp).pack(side="right", padx=2)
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
            ctl = ttk.Frame(right); ctl.pack(fill="x", pady=8)
            s.lname = ttk.Label(ctl, text="(선수 선택)", font=("", 12, "bold")); s.lname.grid(row=0, column=0, columnspan=6, sticky="w")
            for j, (lab, var, a, b, inc) in enumerate((("크기", s.vsc, 0.7, 1.6, 0.01), ("가로 px", s.vdx, -40, 40, 1), ("세로 px", s.vdy, -40, 40, 1))):
                ttk.Label(ctl, text=lab).grid(row=1, column=j * 2, sticky="e", padx=(8, 2))
                sp = ttk.Spinbox(ctl, from_=a, to=b, increment=inc, width=7, textvariable=var, command=s.spin_changed); sp.grid(row=1, column=j * 2 + 1)
                sp.bind("<Return>", lambda e: s.spin_changed())
            ttk.Button(ctl, text="이 선수 초기화(0)", command=s.reset_sel).grid(row=2, column=0, columnspan=3, pady=6, sticky="w")
            ttk.Label(right, text="방향키 1px (Shift 5px) · +/- 크기 0.01 (Shift 0.05) · 0 초기화 · PageUp/Down 페이지", foreground="#555").pack(anchor="w")
            ttk.Label(s.root, textvariable=s.status).pack(fill="x", padx=8, pady=2)

        def pick(s, k, kind):
            p = filedialog.askdirectory() if kind == "dir" else (filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("모두", "*.*")]) if kind == "file" else filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")]))
            if p: s.v[k].set(p)

        def load(s):
            v = {k: s.v[k].get().strip() for k in s.v}
            if not (v["d04"] and v["d06"] and v["csv"]): return messagebox.showwarning("확인", "04 BMP 폴더, 06 머리 BMP 폴더, 04 측정 CSV를 지정하세요.")
            try:
                s.eng = Engine(v["d04"], v["d06"], v["csv"], v["table"] or None, scale_all=float(s.vglob.get()), refine=s.vref.get())
            except Exception as e: return messagebox.showerror("불러오기 실패", str(e))
            json.dump(v, open(s.cfg_path, "w", encoding="utf-8"), ensure_ascii=False)
            s.sel = s.eng.names[0] if s.eng.names else None; s.page = 0; s.draw(); s.show()
            s.status.set(f"{len(s.eng.names)}명 (이름 같은 04·06 쌍). 칸을 클릭해 고르세요.")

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
                im = Image.fromarray(s.eng.render(n)).resize((CELL, CELL), Image.LANCZOS); ph = ImageTk.PhotoImage(im); s.imgs.append(ph)
                s.cv.create_image(x, y, anchor="nw", image=ph)
                col = "#ffa500" if s.eng.edited(n) else "#ddd"
                s.cv.create_text(x + 3, y + CELL + 1, anchor="nw", text=n + (" *" if s.eng.edited(n) else ""), fill=col, font=("", 8))
                if n == s.sel: s.cv.create_rectangle(x + 1, y + 1, x + CELL - 1, y + CELL - 1, outline="#00e0ff", width=3)
            tot = max(1, (len(s.eng.names) + per - 1) // per); s.lpage.config(text=f"{s.page + 1} / {tot}")

        def on_click(s, e):
            if not s.eng: return
            c, r = e.x // CELL, e.y // (CELL + LAB); k = s.page * COLS * ROWS + r * COLS + c
            if 0 <= c < COLS and 0 <= r < ROWS and k < len(s.eng.names): s.sel = s.eng.names[k]; s.sync(); s.draw(); s.show(); s.cv.focus_set()

        def sync(s):
            a = s.eng.get(s.sel); s.vsc.set(f"{a[0]:.2f}"); s.vdx.set(f"{a[1]:g}"); s.vdy.set(f"{a[2]:g}")

        def show(s):
            if not (s.eng and s.sel): return
            n = s.sel; s.sync(); s.lname.config(text=n + ("  (보정함)" if s.eng.edited(n) else ""))
            a = Image.fromarray(s.eng.render(n)).resize((PREV, PREV), Image.LANCZOS); b = Image.open(s.eng.f6[n]).convert("RGB").resize((PREV, PREV), Image.LANCZOS)
            s.p1, s.p2 = ImageTk.PhotoImage(a), ImageTk.PhotoImage(b); s.lb1.config(image=s.p1); s.lb2.config(image=s.p2)

        def change(s, sc=None, dx=None, dy=None):
            if not (s.eng and s.sel): return
            a = s.eng.get(s.sel); s.eng.set(s.sel, None if sc is None else a[0] + sc, None if dx is None else a[1] + dx, None if dy is None else a[2] + dy)
            s.eng.save_table() if s.eng.table else None; s.draw(); s.show()

        def spin_changed(s):
            if not (s.eng and s.sel): return
            try: s.eng.set(s.sel, float(s.vsc.get()), float(s.vdx.get()), float(s.vdy.get()))
            except ValueError: return
            s.eng.save_table() if s.eng.table else None; s.draw(); s.show()

        def reset_sel(s):
            if s.eng and s.sel: s.eng.reset(s.sel); s.eng.save_table() if s.eng.table else None; s.draw(); s.show()

        def on_key(s, e):
            if not s.eng or isinstance(s.root.focus_get(), (ttk.Entry, ttk.Spinbox, tk.Entry)): return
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
            if not s.eng.table:
                p = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
                if not p: return
                s.eng.table = p; s.v["table"].set(p)
            s.eng.save_table(); s.status.set("보정표 저장: " + s.eng.table)

        def _job(s, fn):
            if s.busy: return
            s.busy = True
            def run():
                try: s.q.put(("done", fn(lambda i, n, nm: s.q.put(("p", f"{i}/{n} {nm}")))))
                except Exception as e: s.q.put(("err", str(e)))
            threading.Thread(target=run, daemon=True).start()

        def do_bmp(s):
            if not (s.eng and s.v["out"].get().strip()): return messagebox.showwarning("확인", "불러온 뒤 저장 폴더를 지정하세요.")
            out = s.v["out"].get().strip(); s._job(lambda cb: f"BMP {len(s.eng.export_bmp(out, cb=cb))}장 저장: {out}")

        def do_fsh(s):
            if not (s.eng and s.v["out"].get().strip() and s.v["fsh"].get().strip()): return messagebox.showwarning("확인", "저장 폴더와 06 원본 fsh 폴더를 지정하세요.")
            out, fs = s.v["out"].get().strip(), s.v["fsh"].get().strip()
            def job(cb):
                s.eng.export_bmp(out); ok, fail = s.eng.export_fsh(fs, out, os.path.join(out, "fsh"), cb=cb)
                return f"fsh {ok}개 저장: {os.path.join(out, 'fsh')}" + (f" / 실패 {len(fail)}: {fail[:3]}" if fail else "")
            s._job(job)

        def _poll(s):
            try:
                while True:
                    k, m = s.q.get_nowait()
                    if k == "p": s.status.set("작업 중 " + m)
                    else: s.busy = False; s.status.set(m if k == "done" else "오류: " + m)
            except queue.Empty: pass
            s.root.after(150, s._poll)

    root = tk.Tk(); App(root); root.mainloop()

if __name__ == "__main__":
    run_gui()
