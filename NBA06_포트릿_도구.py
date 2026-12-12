# -*- coding: utf-8 -*-
"""
NBA Live 06 선수 포트릿(plyrprts~ID.big) 제작/편집 도구
  [A] PNG 시트(예: 5x5)를 칸별로 잘라 선수 ID를 붙이고 plyrprts~ID.big 을 일괄 생성
  [B] 기존 plyrprts~*.big 을 열어 내용 확인 / 그림 교체 / PNG로 내보내기 / 새 ID로 복제 저장
필요 파일(같은 폴더): NBA06_포트릿_BIG모듈.py   (틀 BIG: plyrprts~blank__.big 을 같은 폴더에 두면 자동으로 사용)
실행: python NBA06_포트릿_도구.py      (원본 BIG은 절대 덮어쓰지 않고 항상 지정한 '출력 폴더'에 저장)
주의: 이 게임의 포트릿 텍스처는 128x128 입니다(실측). 256 칸 시트는 128로 줄여서 들어갑니다.
"""
import os, sys, re, csv, glob, importlib.util
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("prtmod", HERE / "NBA06_포트릿_BIG모듈.py")
M = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(M)

GUIDE_DEFAULT = (128, 112)        # ebo 안의 값에서 추정한 화면 표시 크기. 미확인 → 화면에서 수정 가능


# ───────────── 순수 함수 (GUI 없이 테스트 가능) ─────────────
def crop_cells(sheet, cols, rows):
    """시트 → [(칸번호0.., RGBA 이미지, 비었는가)] (왼쪽→오른쪽, 위→아래)"""
    sheet = sheet.convert("RGBA")
    cw, ch = sheet.width // cols, sheet.height // rows
    out = []
    for r in range(rows):
        for c in range(cols):
            im = sheet.crop((c * cw, r * ch, (c + 1) * cw, (r + 1) * ch))
            a = np.asarray(im)
            empty = bool((a[..., 3] == 0).all()) if (a[..., 3] < 255).any() else False
            out.append((r * cols + c, im, empty))
    return out


def ids_from_path(p):
    """폴더/파일에서 ID 후보를 읽는다. 폴더: plyrprts~ID.big, ID.fsh, ID.viv 파일명. txt/csv: 모든 칸(헤더 제외)의 단어."""
    p = str(p); ids = []
    if os.path.isdir(p):
        for f in sorted(os.listdir(p)):
            b, e = os.path.splitext(f)
            if e.lower() not in (".big", ".fsh", ".viv", ".bmp", ".png"):
                continue
            b = re.sub(r"^plyrprts~?", "", b, flags=re.I)
            b = re.split(r"_texture|_bhed|\s", b)[0]
            n = M.norm_id(b)
            if n: ids.append(n)
    elif os.path.isfile(p):
        raw = open(p, "rb").read()
        try: txt = raw.decode("utf-8-sig")
        except UnicodeDecodeError: txt = raw.decode("cp949", "replace")
        for line in txt.splitlines():
            for tok in re.split(r"[,\t;]", line):
                n = M.norm_id(re.sub(r"^plyrprts~?|\.big$|\.fsh$", "", tok.strip(), flags=re.I))
                if n: ids.append(n)
    seen, out = set(), []
    for i in ids:
        if i not in seen: seen.add(i); out.append(i)
    return out


def sheet_index_names(sheet_path, cells):
    """시트 옆에 얼굴_그리드.py가 만든 '시트_색인.csv'가 있으면 그 칸 이름을 돌려준다. 없으면 {}"""
    d = os.path.dirname(os.path.abspath(sheet_path)); f = os.path.join(d, "시트_색인.csv")
    m = re.search(r"시트_(\d+)", os.path.basename(sheet_path))
    if not (os.path.exists(f) and m): return {}
    sh = int(m.group(1)); res = {}
    for r in csv.reader(open(f, encoding="utf-8-sig")):
        if len(r) >= 3 and r[0].isdigit() and int(r[0]) == sh and r[1].isdigit():
            res[int(r[1]) - 1] = r[2]
    return res


def auto_match(cell_ids, filled, ids, names=None):
    """cell_ids: 현재 칸별 ID 리스트(수정됨), filled: 그림이 있는 칸 번호 리스트, ids: ID 후보,
    names: {칸: 이름}(색인 CSV). 이미 입력된 칸은 건드리지 않는다. → (새 리스트, 매칭 개수)"""
    out = list(cell_ids); used = {x for x in out if x}; n = 0
    pool = [i for i in ids if i not in used]
    if names:
        low = {i.lower().strip("_"): i for i in pool}
        for k in filled:
            if out[k]: continue
            nm = re.sub(r"[^a-z0-9]", "", names.get(k, "").lower())
            hit = low.get(nm) or next((v for kk, v in low.items() if nm and (kk.startswith(nm) or nm.startswith(kk))), None)
            if hit and hit not in used:
                out[k] = hit; used.add(hit); n += 1
        pool = [i for i in pool if i not in used]
    for k in filled:
        if out[k] or not pool: continue
        out[k] = pool.pop(0); used.add(out[k]); n += 1
    return out, n


def check_ids(pairs):
    """pairs [(칸, 입력문자열)] → (정리된 {칸:ID}, 문제 문자열 리스트)"""
    res, bad, seen = {}, [], {}
    for k, s in pairs:
        s = (s or "").strip()
        if not s: continue
        n = M.norm_id(s)
        if n is None: bad.append("칸 %d: '%s' 는 영문/숫자/_ 7글자 이하가 아님" % (k + 1, s)); continue
        if n in seen: bad.append("칸 %d: ID %s 가 칸 %d 와 중복" % (k + 1, n, seen[n] + 1)); continue
        seen[n] = k; res[k] = n
    return res, bad


def find_default_template():
    for pat in ("plyrprts~*.big", "plyrprts*.big"):
        fs = sorted(glob.glob(str(HERE / pat)))
        fs.sort(key=lambda f: 0 if "blank" not in f.lower() else 1)     # 일반 BIG 우선, blank는 마지막
        if fs: return fs[0]
    return None


def draw_preview(im, zoom=2, guide=None):
    """투명 영역을 체크무늬로 깔고 확대. guide=(w,h)면 왼쪽 위 기준 점선 사각형(화면 표시 영역 추정)"""
    im = im.convert("RGBA"); w, h = im.size
    bg = np.zeros((h, w, 3), np.uint8); yy, xx = np.mgrid[0:h, 0:w]
    bg[...] = np.where(((yy // 8 + xx // 8) % 2)[..., None] == 0, 200, 150)
    base = Image.fromarray(bg, "RGB").convert("RGBA"); base.alpha_composite(im)
    base = base.resize((w * zoom, h * zoom), Image.NEAREST); d = ImageDraw.Draw(base)
    if guide:
        gw, gh = guide; sx = w / M.PIX
        x1, y1 = int(gw * sx * zoom) - 1, int(gh * sx * zoom) - 1
        for x in range(0, x1, 8): d.line([(x, y1), (min(x + 4, x1), y1)], fill=(255, 0, 0, 255))
        for y in range(0, y1, 8): d.line([(x1, y), (x1, min(y + 4, y1))], fill=(255, 0, 0, 255))
    return base.convert("RGB")


# ───────────── GUI ─────────────
def run_gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import ImageTk

    root = tk.Tk(); root.title("NBA Live 06 포트릿 도구"); root.geometry("1180x800")
    st = {"tpl": None, "tpl_path": "", "out": "", "sheet": None, "sheet_path": "", "cells": [], "ids": [], "thumbs": {}, "entries": [],
          "items": [], "sel": None, "pimg": None}
    status = tk.StringVar(value="PNG 시트를 열거나 [BIG 편집] 탭에서 BIG을 여세요.")

    def say(t): status.set(t); root.update_idletasks()
    def err(e): messagebox.showerror("오류", str(e)); say("오류: %s" % e)

    # ── 위쪽 공통(틀 BIG / 출력 폴더)
    top = ttk.Frame(root); top.pack(fill="x", padx=8, pady=4)
    lt = tk.StringVar(value="틀 BIG: (없음)"); lo = tk.StringVar(value="출력 폴더: (선택 필요)")

    def set_tpl(path):
        try:
            st["tpl"] = M.load_template(path); st["tpl_path"] = path
            lt.set("틀 BIG: %s  (ID %s, %dx%d)" % (os.path.basename(path), st["tpl"].id, st["tpl"].w, st["tpl"].h))
        except Exception as e: err(e)

    def pick_tpl():
        p = filedialog.askopenfilename(title="틀로 쓸 plyrprts BIG", filetypes=[("BIG", "*.big"), ("모든 파일", "*.*")])
        if p: set_tpl(p)

    def pick_out():
        p = filedialog.askdirectory(title="출력 폴더 (원본과 다른 폴더)")
        if p: st["out"] = p; lo.set("출력 폴더: " + p)

    ttk.Button(top, text="틀 BIG 선택", command=pick_tpl).pack(side="left")
    ttk.Label(top, textvariable=lt).pack(side="left", padx=8)
    ttk.Button(top, text="출력 폴더 선택", command=pick_out).pack(side="left", padx=(16, 0))
    ttk.Label(top, textvariable=lo).pack(side="left", padx=8)
    d0 = find_default_template()
    if d0: set_tpl(d0)

    nb = ttk.Notebook(root); nb.pack(fill="both", expand=True, padx=8)
    ta = ttk.Frame(nb); tb = ttk.Frame(nb)
    nb.add(ta, text=" A. PNG 시트로 일괄 제작 "); nb.add(tb, text=" B. 기존 BIG 편집 ")
    ttk.Label(root, textvariable=status, foreground="#0050c0", font=("", 10, "bold")).pack(fill="x", padx=10, pady=4)

    # ═════ A 탭
    bar = ttk.Frame(ta); bar.pack(fill="x", pady=4)
    cols_v = tk.IntVar(value=5); rows_v = tk.IntVar(value=5); guide_v = tk.BooleanVar(value=True)
    gw_v = tk.IntVar(value=GUIDE_DEFAULT[0]); gh_v = tk.IntVar(value=GUIDE_DEFAULT[1]); fit_v = tk.StringVar(value="stretch")
    ttk.Button(bar, text="PNG 시트 열기", command=lambda: open_sheet()).pack(side="left")
    ttk.Label(bar, text=" 가로칸").pack(side="left"); ttk.Spinbox(bar, from_=1, to=20, width=3, textvariable=cols_v).pack(side="left")
    ttk.Label(bar, text=" 세로칸").pack(side="left"); ttk.Spinbox(bar, from_=1, to=20, width=3, textvariable=rows_v).pack(side="left")
    ttk.Button(bar, text="다시 자르기", command=lambda: rebuild()).pack(side="left", padx=4)
    ttk.Button(bar, text="ID 목록 불러오기(폴더/txt/csv)", command=lambda: load_ids()).pack(side="left", padx=(12, 0))
    ttk.Button(bar, text="자동 매칭", command=lambda: do_auto()).pack(side="left", padx=4)
    ttk.Button(bar, text="BIG 생성", command=lambda: generate()).pack(side="left", padx=(12, 0))
    bar2 = ttk.Frame(ta); bar2.pack(fill="x")
    ttk.Checkbutton(bar2, text="게임 표시영역 안내선(추정·미확인)", variable=guide_v, command=lambda: redraw()).pack(side="left")
    ttk.Label(bar2, text=" 폭").pack(side="left"); ttk.Entry(bar2, width=4, textvariable=gw_v).pack(side="left")
    ttk.Label(bar2, text=" 높이").pack(side="left"); ttk.Entry(bar2, width=4, textvariable=gh_v).pack(side="left")
    ttk.Label(bar2, text="   128 기준, 왼쪽 위부터   ·  맞추기").pack(side="left")
    ttk.Combobox(bar2, width=9, state="readonly", values=("stretch", "contain"), textvariable=fit_v).pack(side="left")
    ttk.Label(bar2, text="(칸 전체 늘림 / 비율 유지)").pack(side="left")

    cv = tk.Canvas(ta, bg="#303030"); sb = ttk.Scrollbar(ta, orient="vertical", command=cv.yview)
    cv.configure(yscrollcommand=sb.set); sb.pack(side="right", fill="y"); cv.pack(fill="both", expand=True)
    inner = ttk.Frame(cv); cv.create_window((0, 0), window=inner, anchor="nw")
    inner.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))

    def guide():
        try: return (int(gw_v.get()), int(gh_v.get())) if guide_v.get() else None
        except Exception: return None

    def redraw():
        for k, (lab, im) in st["thumbs"].items():
            ph = ImageTk.PhotoImage(draw_preview(M.to_portrait_rgba(im, M.PIX, fit_v.get()), 1, guide()))
            lab.configure(image=ph); lab.image = ph

    def rebuild():
        if st["sheet"] is None: return
        for w in inner.winfo_children(): w.destroy()
        st["thumbs"] = {}; st["entries"] = []; old = {}
        cols, rows = cols_v.get(), rows_v.get()
        st["cells"] = crop_cells(st["sheet"], cols, rows)
        cw, ch = st["sheet"].width // cols, st["sheet"].height // rows
        names = sheet_index_names(st["sheet_path"], st["cells"])
        for k, im, empty in st["cells"]:
            r, c = divmod(k, cols); f = ttk.Frame(inner, relief="groove"); f.grid(row=r, column=c, padx=2, pady=2)
            lab = ttk.Label(f); lab.pack(); v = tk.StringVar(); e = ttk.Entry(f, width=14, textvariable=v)
            if names.get(k): ttk.Label(f, text=names[k], foreground="#888").pack()
            e.pack(); st["entries"].append(v)
            if empty: e.configure(state="disabled"); ttk.Label(f, text="(빈 칸)", foreground="#a00").pack()
            st["thumbs"][k] = (lab, im)
        redraw()
        say("시트 %dx%d → %d칸 (칸 크기 %dx%d → 128로 축소). 빈 칸 %d" % (st["sheet"].width, st["sheet"].height, len(st["cells"]), cw, ch, sum(1 for _, _, e in st["cells"] if e)))
        if st["sheet"].width % cols or st["sheet"].height % rows:
            messagebox.showwarning("확인", "시트 크기가 칸 수로 나누어떨어지지 않습니다. 가장자리가 잘릴 수 있어요.")

    def open_sheet():
        p = filedialog.askopenfilename(title="PNG 스프라이트 시트", filetypes=[("이미지", "*.png *.bmp *.jpg *.tga"), ("모든 파일", "*.*")])
        if not p: return
        try:
            st["sheet"] = Image.open(p); st["sheet_path"] = p; st["sheet"].load()
            w = st["sheet"].width
            h = st["sheet"].height
            if w == h == 1280: cols_v.set(5); rows_v.set(5)
            elif w % M.PIX == 0 and h % M.PIX == 0: cols_v.set(w // M.PIX); rows_v.set(h // M.PIX)   # 128 배수면 칸=128 로 자동 (예: 1024x768 → 8x6)
            rebuild()
        except Exception as e: err(e)

    def load_ids():
        p = filedialog.askdirectory(title="ID가 되는 파일들이 있는 폴더 (취소 → txt/csv 선택)")
        if not p:
            p = filedialog.askopenfilename(title="ID 목록 txt/csv", filetypes=[("텍스트", "*.txt *.csv"), ("모든 파일", "*.*")])
        if not p: return
        st["ids"] = ids_from_path(p); say("ID 후보 %d개 불러옴: %s" % (len(st["ids"]), ", ".join(st["ids"][:6]) + (" …" if len(st["ids"]) > 6 else "")))

    def do_auto():
        if not st["cells"]: return say("먼저 PNG 시트를 여세요.")
        if not st["ids"]: return say("먼저 ID 목록을 불러오세요(없으면 칸마다 직접 입력).")
        cur = [v.get().strip().upper() for v in st["entries"]]
        filled = [k for k, _, e in st["cells"] if not e]
        new, n = auto_match(cur, filled, st["ids"], sheet_index_names(st["sheet_path"], st["cells"]))
        for v, x in zip(st["entries"], new): v.set(x)
        say("자동 매칭 %d칸 (남은 ID %d개). 틀린 칸은 직접 고치세요." % (n, max(0, len(st["ids"]) - sum(1 for x in new if x))))

    def need_ready():
        if st["tpl"] is None: raise ValueError("틀 BIG이 없습니다. [틀 BIG 선택]으로 plyrprts~*.big 을 고르세요.")
        if not st["out"]: raise ValueError("[출력 폴더 선택]을 먼저 하세요.")

    def write_safe(name, data):
        path = os.path.join(st["out"], name)
        with open(path, "wb") as fh: fh.write(data)
        return path

    def generate():
        try:
            need_ready()
            if not st["cells"]: raise ValueError("PNG 시트를 먼저 여세요.")
            res, bad = check_ids([(k, st["entries"][k].get()) for k, _, e in st["cells"] if not e])
            if bad: raise ValueError("ID 문제:\n" + "\n".join(bad))
            if not res: raise ValueError("ID가 입력된 칸이 없습니다.")
            exist = [M.out_name(i) for i in res.values() if os.path.exists(os.path.join(st["out"], M.out_name(i)))]
            if exist and not messagebox.askyesno("덮어쓰기", "출력 폴더에 이미 있는 파일 %d개를 덮어쓸까요?\n(%s …)" % (len(exist), exist[0])): return
            os.makedirs(st["out"], exist_ok=True); n = 0
            for k, pid in res.items():
                im = M.to_portrait_rgba(st["cells"][k][1], M.PIX, fit_v.get())
                data = M.make_big(st["tpl"], pid, im)
                chk = M.Portrait(data)                                # 만든 걸 다시 읽어 확인
                assert chk.id == pid and chk.name_ok and chk.w == M.PIX
                write_safe(M.out_name(pid), data); n += 1
            say("완료: %d개 BIG 생성 → %s" % (n, st["out"]))
            messagebox.showinfo("완료", "%d개 BIG 파일을 만들었습니다.\n%s\n\n게임 폴더(sgsm 등)에 넣어 테스트하세요. (게임 안 동작은 아직 미확인)" % (n, st["out"]))
        except Exception as e: err(e)

    # ═════ B 탭
    lb_f = ttk.Frame(tb); lb_f.pack(side="left", fill="y", padx=4, pady=4)
    bb = ttk.Frame(lb_f); bb.pack(fill="x")
    ttk.Button(bb, text="BIG 파일 열기", command=lambda: b_open_files()).pack(side="left")
    ttk.Button(bb, text="폴더 열기", command=lambda: b_open_dir()).pack(side="left", padx=3)
    lb = tk.Listbox(lb_f, width=28, height=34, exportselection=False); lb.pack(fill="y", expand=True, pady=4)
    right = ttk.Frame(tb); right.pack(side="left", fill="both", expand=True, padx=8, pady=4)
    bb2 = ttk.Frame(right); bb2.pack(fill="x")
    pv = ttk.Label(right); pv.pack(pady=6)
    info = tk.Text(right, height=10, width=70); info.pack(fill="x")
    gg = tk.BooleanVar(value=True)

    def b_refresh_list():
        lb.delete(0, "end")
        for it in st["items"]:
            lb.insert("end", ("● " if it["new"] is not None else "  ") + it["p"].id + ("" if it["p"].name_ok else "  (ebo 이름 다름)"))

    def b_add(path):
        try:
            p = M.load_template(path); st["items"].append({"path": path, "p": p, "new": None})
        except Exception as e: say("건너뜀 %s: %s" % (os.path.basename(path), e))

    def b_open_files():
        fs = filedialog.askopenfilenames(title="plyrprts BIG 파일들", filetypes=[("BIG", "*.big"), ("모든 파일", "*.*")])
        for f in fs: b_add(f)
        b_refresh_list(); say("BIG %d개 열림" % len(st["items"]))

    def b_open_dir():
        d = filedialog.askdirectory(title="plyrprts BIG 폴더")
        if not d: return
        for f in sorted(glob.glob(os.path.join(d, "plyrprts*.big"))): b_add(f)
        b_refresh_list(); say("BIG %d개 열림" % len(st["items"]))

    def cur():
        s = lb.curselection()
        return st["items"][s[0]] if s else None

    def b_show(_=None):
        it = cur()
        if not it: return
        im = it["new"] if it["new"] is not None else it["p"].image()
        ph = ImageTk.PhotoImage(draw_preview(im, 3, guide() if gg.get() else None)); pv.configure(image=ph); pv.image = ph
        info.delete("1.0", "end"); info.insert("end", it["p"].info() + ("\n\n※ 그림이 교체됨(아직 저장 전)" if it["new"] is not None else ""))
    lb.bind("<<ListboxSelect>>", b_show)
    ttk.Checkbutton(bb2, text="표시영역 안내선(추정)", variable=gg, command=b_show).pack(side="left")

    def b_replace():
        it = cur()
        if not it: return say("목록에서 선택하세요.")
        p = filedialog.askopenfilename(title="교체할 PNG", filetypes=[("이미지", "*.png *.bmp *.tga *.jpg"), ("모든 파일", "*.*")])
        if not p: return
        try: it["new"] = M.to_portrait_rgba(Image.open(p), M.PIX, fit_v.get()); b_refresh_list(); lb.selection_set(st["items"].index(it)); b_show()
        except Exception as e: err(e)

    def b_bulk():
        d = filedialog.askdirectory(title="ID와 같은 이름의 PNG가 든 폴더 (예: JEHOJAN.png)")
        if not d: return
        n = 0
        for it in st["items"]:
            for ext in (".png", ".bmp", ".tga"):
                f = os.path.join(d, it["p"].id + ext)
                f2 = next((x for x in glob.glob(os.path.join(d, "*" + ext)) if os.path.splitext(os.path.basename(x))[0].upper() == it["p"].id.upper()), None)
                if f2:
                    try: it["new"] = M.to_portrait_rgba(Image.open(f2), M.PIX, fit_v.get()); n += 1; break
                    except Exception as e: say("실패 %s: %s" % (f2, e))
        b_refresh_list(); say("일괄 교체 %d개 (ID와 같은 파일명으로 매칭)" % n)

    def b_export():
        it = cur()
        if not it: return say("목록에서 선택하세요.")
        p = filedialog.asksaveasfilename(defaultextension=".png", initialfile=it["p"].id + ".png", filetypes=[("PNG", "*.png")])
        if p: (it["new"] if it["new"] is not None else it["p"].image()).save(p); say("저장: " + p)

    def b_save(rename=False):
        try:
            if not st["out"]: raise ValueError("[출력 폴더 선택]을 먼저 하세요 (원본과 다른 폴더).")
            os.makedirs(st["out"], exist_ok=True); n = 0
            targets = [cur()] if rename else [i for i in st["items"] if i["new"] is not None]
            if rename and not targets[0]: raise ValueError("목록에서 선택하세요.")
            if not targets: raise ValueError("교체된 항목이 없습니다.")
            for it in targets:
                if rename:
                    from tkinter import simpledialog
                    nid = simpledialog.askstring("새 ID", "새 선수 ID (영문/숫자/_ 7글자 이하):", parent=root)
                    if not nid: return
                    data = M.make_big(it["p"], nid, it["new"] if it["new"] is not None else it["p"].image()); name = M.out_name(nid)
                else:
                    data = M.replace_image(it["p"], it["new"]); name = os.path.basename(it["path"])
                    if not name.lower().startswith("plyrprts"): name = M.out_name(it["p"].id)
                dst = os.path.join(st["out"], name)
                if os.path.abspath(dst) == os.path.abspath(it["path"]): raise ValueError("원본과 같은 위치입니다. 다른 출력 폴더를 고르세요.")
                M.Portrait(data)
                open(dst, "wb").write(data); n += 1
            say("저장 %d개 → %s" % (n, st["out"]))
        except Exception as e: err(e)

    ttk.Button(bb2, text="선택 항목 PNG로 교체", command=b_replace).pack(side="left", padx=4)
    ttk.Button(bb2, text="폴더 PNG로 일괄 교체(ID=파일명)", command=b_bulk).pack(side="left")
    ttk.Button(bb2, text="PNG로 내보내기", command=b_export).pack(side="left", padx=4)
    ttk.Button(bb2, text="교체된 것 저장", command=lambda: b_save(False)).pack(side="left")
    ttk.Button(bb2, text="새 ID로 복제 저장", command=lambda: b_save(True)).pack(side="left", padx=4)

    root.mainloop()


if __name__ == "__main__":
    run_gui()
