#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NBA Live 04 VIV / FSH batch extractor
- BIGF/BIGH VIV archives, including nested archives
- Extracts FSH files without modifying their bytes
- Converts supported ShpF and classic SHPI DXT1/DXT3 textures to 32-bit BMP
- SHPI image blocks are bounded by their declared block size; mipmaps and
  trailing binary attachments are not mixed into the base-level BMP.
Python standard library only.
"""
from __future__ import annotations
import os, struct, threading, queue
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

VIV_MAGIC = (b"BIGF", b"BIGH")
FSH_MAGIC = (b"ShpF", b"SHPI", b"SHPS", b"SHPP", b"SHPX", b"SHPM", b"SHPG", b"SHPA")

def safe_name(name: str) -> str:
    name = name.replace("\\", "_").replace("/", "_").replace(":", "_")
    name = "".join(c for c in name if c >= " " and c not in '<>:"/\\|?*')
    return name.strip(" .") or "unnamed"

def parse_viv(data: bytes):
    if len(data) < 16 or data[:4] not in VIV_MAGIC:
        raise ValueError("BIGF/BIGH 헤더가 아닙니다.")
    magic = data[:4]
    # Some NBA Live archives store archive_size little-endian while the
    # directory fields remain big-endian. Prefer the value matching file size.
    size_be = struct.unpack_from(">I", data, 4)[0]
    size_le = struct.unpack_from("<I", data, 4)[0]
    archive_size = len(data) if len(data) in (size_be, size_le) else (
        size_le if abs(size_le-len(data)) < abs(size_be-len(data)) else size_be)
    count = struct.unpack_from(">I", data, 8)[0]
    dir_size = struct.unpack_from(">I", data, 12)[0]
    if count > 100000:
        raise ValueError(f"비정상적인 엔트리 수: {count}")
    pos, entries = 16, []
    for i in range(count):
        if pos + 8 > len(data):
            raise ValueError("VIV 디렉터리가 파일 끝을 넘었습니다.")
        off, size = struct.unpack_from(">II", data, pos)
        pos += 8
        end = data.find(b"\0", pos)
        if end < 0:
            raise ValueError("VIV 파일명이 종료되지 않았습니다.")
        raw_name = data[pos:end]
        pos = end + 1
        name = raw_name.decode("latin-1", errors="replace")
        if off > len(data) or size > len(data) - off:
            raise ValueError(f"엔트리 범위 오류: {name} (offset={off}, size={size})")
        entries.append((name, off, size))
    return entries, {"magic": magic.decode("ascii"), "archive_size": archive_size,
                     "size_be": size_be, "size_le": size_le, "dir_size": dir_size}

def rgb565(v):
    return (((v >> 11) & 31) * 255 // 31,
            ((v >> 5) & 63) * 255 // 63,
            (v & 31) * 255 // 31)

def decode_dxt_color(block: bytes, transparent: bool):
    c0, c1 = struct.unpack_from("<HH", block, 0)
    a, b = rgb565(c0), rgb565(c1)
    colors = [a, b]
    if c0 > c1 or not transparent:
        colors += [tuple((2*a[i]+b[i])//3 for i in range(3)),
                   tuple((a[i]+2*b[i])//3 for i in range(3))]
    else:
        colors += [tuple((a[i]+b[i])//2 for i in range(3)), (0,0,0)]
    bits = struct.unpack_from("<I", block, 4)[0]
    out = []
    for i in range(16):
        k = (bits >> (2*i)) & 3
        alpha = 0 if transparent and c0 <= c1 and k == 3 else 255
        out.append((*colors[k], alpha))
    return out

def decode_dxt_level(data: bytes, width: int, height: int, fmt: int):
    block_bytes = 8 if fmt == 96 else 16
    bx_count, by_count = (width+3)//4, (height+3)//4
    expected = bx_count * by_count * block_bytes
    if len(data) != expected:
        raise ValueError(f"DXT 데이터 길이 불일치: 필요 {expected}, 실제 {len(data)}")
    rgba = bytearray(width * height * 4)
    p = 0
    for by in range(by_count):
        for bx in range(bx_count):
            if fmt == 96:
                colors = decode_dxt_color(data[p:p+8], True)
                p += 8
            else:
                alpha_bits = int.from_bytes(data[p:p+8], "little")
                colors = decode_dxt_color(data[p+8:p+16], False)
                for i in range(16):
                    colors[i] = (*colors[i][:3], ((alpha_bits >> (4*i)) & 15) * 17)
                p += 16
            for py in range(4):
                for px in range(4):
                    x, y = bx*4+px, by*4+py
                    if x >= width or y >= height:
                        continue
                    r,g,b,a = colors[py*4+px]
                    q = (y*width+x)*4
                    rgba[q:q+4] = bytes((r,g,b,a))
    return bytes(rgba)

def write_bmp(path: Path, width: int, height: int, rgba: bytes):
    # Windows 32-bit BI_RGB BMP; rows stored bottom-up in BGRA order.
    row_bytes = width * 4
    pixel_bytes = row_bytes * height
    file_size = 14 + 40 + pixel_bytes
    with path.open("wb") as f:
        f.write(b"BM")
        f.write(struct.pack("<IHHI", file_size, 0, 0, 54))
        f.write(struct.pack("<IiiHHIIiiII", 40, width, height, 1, 32, 0,
                            pixel_bytes, 2835, 2835, 0, 0))
        for y in range(height-1, -1, -1):
            row = bytearray(row_bytes)
            for x in range(width):
                s = (y*width+x)*4
                d = x*4
                r,g,b,a = rgba[s:s+4]
                row[d:d+4] = bytes((b,g,r,a))
            f.write(row)

def parse_shpi_to_bmps(fsh_data: bytes, stem: str, out_dir: Path):
    """Decode classic SHPI entries (little-endian directory + 16-byte image headers)."""
    if len(fsh_data) < 16 or fsh_data[:4] != b"SHPI":
        raise ValueError("SHPI 헤더가 아닙니다.")
    declared_size = struct.unpack_from("<I", fsh_data, 4)[0]
    count = struct.unpack_from("<I", fsh_data, 8)[0]
    file_limit = declared_size if 16 <= declared_size <= len(fsh_data) else len(fsh_data)
    if declared_size > len(fsh_data):
        raise ValueError(f"SHPI 선언 크기가 실제 파일보다 큽니다: {declared_size}")
    if count > 4096 or 16 + count * 8 > file_limit:
        raise ValueError(f"SHPI 디렉터리 크기/항목 수가 비정상입니다: {count}")
    entries = []
    pos = 16
    for _ in range(count):
        tag = fsh_data[pos:pos+4].decode("latin-1", errors="replace").rstrip("\0 ") or "unnamed"
        off = struct.unpack_from("<I", fsh_data, pos+4)[0]
        pos += 8
        if off < 16 + count * 8 or off + 16 > file_limit:
            raise ValueError(f"SHPI 항목 오프셋 오류: {tag} ({off})")
        entries.append({"tag": tag, "off": off})
    entries.sort(key=lambda e: e["off"])
    converted = []
    for i, entry in enumerate(entries):
        off = entry["off"]
        next_off = entries[i+1]["off"] if i+1 < len(entries) else file_limit
        if next_off <= off or off + 16 > next_off:
            raise ValueError(f"SHPI 항목 경계 오류: {entry['tag']}")
        record_id = fsh_data[off]
        image_type = record_id & 0x7F
        block_size = int.from_bytes(fsh_data[off+1:off+4], "little")
        width, height = struct.unpack_from("<HH", fsh_data, off+4)
        mip_count = struct.unpack_from("<H", fsh_data, off+14)[0] >> 12
        if image_type not in (0x60, 0x61):
            continue
        if record_id & 0x80:
            raise ValueError(f"{entry['tag']}: 압축 플래그가 있는 SHPI 항목은 별도 압축 해제가 필요합니다.")
        if not (1 <= width <= 4096 and 1 <= height <= 4096 and mip_count <= 15):
            raise ValueError(f"비정상 SHPI 이미지 정보: {entry['tag']} {width}x{height}, mip={mip_count}")
        block_end = off + block_size if block_size else next_off
        if block_size and (block_size < 16 or block_end > next_off or block_end > file_limit):
            raise ValueError(f"SHPI 이미지 블록 크기 오류: {entry['tag']} (size={block_size})")
        data_start = off + 16
        data_end = block_end
        fmt = 96 if image_type == 0x60 else 97
        block_bytes = 8 if fmt == 96 else 16
        level_sizes, w, h = [], width, height
        for _ in range(mip_count + 1):
            level_sizes.append(((w + 3)//4) * ((h + 3)//4) * block_bytes)
            w, h = max(1, w//2), max(1, h//2)
        required = sum(level_sizes)
        available = data_end - data_start
        if required > available:
            raise ValueError(
                f"{entry['tag']}: DXT 데이터가 잘렸습니다 (필요 {required}, 블록 내 {available})"
            )
        pixels = decode_dxt_level(
            fsh_data[data_start:data_start+level_sizes[0]], width, height, fmt
        )
        filename = safe_name(f"{stem}_{entry['tag']}_{width}x{height}.bmp")
        write_bmp(out_dir/filename, width, height, pixels)
        converted.append(filename)
    if not converted:
        raise ValueError("SHPI 안에서 지원하는 DXT1(0x60)/DXT3(0x61) 이미지를 찾지 못했습니다.")
    return converted

def _refpack_if_needed(data: bytes) -> bytes:
    """EA RefPack(0x10 0xFB 시작)으로 압축된 fsh면 풀어서 돌려준다. 풀 수 없으면 원본 그대로."""
    if len(data) > 4 and data[0] == 0x10 and data[1] == 0xFB:
        try:
            import importlib.util
            p = Path(__file__).resolve().parent / "NBA06_포트릿_BIG모듈.py"
            spec = importlib.util.spec_from_file_location("prt_big_x", p); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            return mod.refdec(data)
        except Exception:
            return data
    return data

def parse_shpf_to_bmps(fsh_data: bytes, stem: str, out_dir: Path):
    fsh_data = _refpack_if_needed(fsh_data)
    if fsh_data[:4] == b"SHPI":
        return parse_shpi_to_bmps(fsh_data, stem, out_dir)
    if fsh_data[:4] != b"ShpF":
        raise ValueError("지원하는 ShpF/SHPI 헤더가 아닙니다.")
    if len(fsh_data) < 16:
        raise ValueError("ShpF 헤더가 너무 짧습니다.")
    declared_size = struct.unpack_from("<I", fsh_data, 4)[0]
    count = struct.unpack_from(">I", fsh_data, 8)[0]
    toc = struct.unpack_from(">I", fsh_data, 12)[0]
    if not 1 <= count <= 128 or toc < 16 or toc > len(fsh_data):
        raise ValueError("ShpF 헤더/디렉터리 값이 비정상입니다.")
    pos, entries = 16, []
    for _ in range(count):
        if pos + 8 > len(fsh_data):
            raise ValueError("ShpF 디렉터리가 잘렸습니다.")
        off, size = struct.unpack_from(">II", fsh_data, pos)
        pos += 8
        end = fsh_data.find(b"\0", pos)
        if end < 0:
            raise ValueError("ShpF 태그 문자열이 종료되지 않았습니다.")
        tag = fsh_data[pos:end].decode("latin-1", errors="replace")
        pos = end + 1
        if off + 32 > len(fsh_data):
            raise ValueError(f"텍스처 헤더 범위 오류: {tag}")
        entries.append({"off":off, "size":size, "tag":tag})
    entries.sort(key=lambda e:e["off"])
    converted = []
    for i,e in enumerate(entries):
        end = entries[i+1]["off"] if i+1 < len(entries) else min(
            declared_size if declared_size else len(fsh_data), len(fsh_data))
        off = e["off"]
        fmt = fsh_data[off]
        rel = struct.unpack_from("<I", fsh_data, off+8)[0]
        width, height = struct.unpack_from("<II", fsh_data, off+24)
        data_start = off + rel
        data_end = end
        if fmt not in (96,97):
            continue
        if not (1 <= width <= 4096 and 1 <= height <= 4096):
            raise ValueError(f"비정상 이미지 크기: {width}x{height} ({e['tag']})")
        mips = (fsh_data[off+1] | fsh_data[off+2]<<8 | fsh_data[off+3]<<16) >> 20 & 15
        level_sizes, w, h = [], width, height
        for _ in range(mips+1):
            level_sizes.append(((w+3)//4)*((h+3)//4)*(8 if fmt==96 else 16))
            w,h = max(1,w//2), max(1,h//2)
        total = sum(level_sizes)
        if data_start < off or data_start > data_end or data_start+total > data_end:
            raise ValueError(f"압축 데이터 길이/위치 불일치: {e['tag']} (예상 {total}, 범위 {data_end-data_start})")
        pixels = decode_dxt_level(fsh_data[data_start:data_start+level_sizes[0]], width, height, fmt)
        filename = safe_name(f"{stem}_{e['tag']}_{width}x{height}.bmp")
        write_bmp(out_dir/filename, width, height, pixels)
        converted.append(filename)
    if not converted:
        raise ValueError("ShpF 안에서 지원하는 DXT1(96)/DXT3(97) 텍스처를 찾지 못했습니다.")
    return converted

class App:
    def __init__(self, root):
        self.root = root
        root.title("NBA Live 04 VIV → FSH / BMP 일괄 추출기")
        root.geometry("780x590")
        self.q = queue.Queue()
        self.running = False
        self.src = tk.StringVar()
        self.dest = tk.StringVar()
        self.do_bmp = tk.BooleanVar(value=True)
        self.recursive = tk.BooleanVar(value=True)
        self._ui()
        self.root.after(100, self._poll)

    def _ui(self):
        pad = {"padx":10, "pady":6}
        top = ttk.Frame(self.root); top.pack(fill="x", **pad)
        ttk.Label(top, text="입력 VIV 파일 또는 폴더").pack(anchor="w")
        r = ttk.Frame(top); r.pack(fill="x")
        ttk.Entry(r, textvariable=self.src).pack(side="left", fill="x", expand=True)
        ttk.Button(r, text="파일 선택", command=self.pick_file).pack(side="left", padx=4)
        ttk.Button(r, text="폴더 선택", command=self.pick_dir).pack(side="left")
        ttk.Label(top, text="출력 폴더").pack(anchor="w", pady=(8,0))
        r = ttk.Frame(top); r.pack(fill="x")
        ttk.Entry(r, textvariable=self.dest).pack(side="left", fill="x", expand=True)
        ttk.Button(r, text="찾아보기", command=self.pick_dest).pack(side="left", padx=4)
        opts = ttk.Frame(self.root); opts.pack(fill="x", **pad)
        ttk.Checkbutton(opts, text="중첩 VIV까지 탐색", variable=self.recursive).pack(side="left", padx=4)
        ttk.Checkbutton(opts, text="지원되는 ShpF 텍스처 BMP 변환", variable=self.do_bmp).pack(side="left", padx=12)
        self.start_btn = ttk.Button(self.root, text="추출 시작", command=self.start)
        self.start_btn.pack(anchor="w", padx=16, pady=5)
        self.progress = ttk.Progressbar(self.root, mode="indeterminate")
        self.progress.pack(fill="x", padx=16, pady=5)
        self.status = tk.StringVar(value="VIV 파일 또는 폴더를 선택하세요.")
        ttk.Label(self.root, textvariable=self.status).pack(anchor="w", padx=16)
        self.log = tk.Text(self.root, height=20, wrap="word")
        self.log.pack(fill="both", expand=True, padx=16, pady=10)
        self.log.configure(state="disabled")

    def log_msg(self, msg):
        self.q.put(("log", msg))

    def pick_file(self):
        p = filedialog.askopenfilename(filetypes=[("VIV archives","*.viv"),("All files","*.*")])
        if p: self.src.set(p)
    def pick_dir(self):
        p = filedialog.askdirectory()
        if p: self.src.set(p)
    def pick_dest(self):
        p = filedialog.askdirectory()
        if p: self.dest.set(p)

    def start(self):
        if self.running: return
        src, dest = Path(self.src.get()), Path(self.dest.get())
        if not src.exists():
            messagebox.showerror("입력 오류", "입력 VIV 파일 또는 폴더를 선택해줘."); return
        if not self.dest.get().strip():
            messagebox.showerror("출력 오류", "출력 폴더를 선택해줘."); return
        self.running = True
        self.start_btn.configure(state="disabled")
        self.progress.start(12)
        threading.Thread(target=self.worker, args=(src,dest,self.do_bmp.get(),self.recursive.get()), daemon=True).start()

    def worker(self, src, dest, do_bmp, recursive):
        try:
            dest.mkdir(parents=True, exist_ok=True)
            files = [src] if src.is_file() else sorted(src.rglob("*.viv"))
            if not recursive and src.is_dir():
                files = sorted(src.glob("*.viv"))
            if not files:
                self.log_msg("VIV 파일을 찾지 못했습니다.")
            totals = {"viv":0,"fsh":0,"bmp":0,"errors":0}
            used = set()
            def unique_path(folder, name):
                candidate = folder/name
                n=1
                while str(candidate).lower() in used or candidate.exists():
                    candidate=folder/f"{Path(name).stem}_{n}{Path(name).suffix}"; n+=1
                used.add(str(candidate).lower())
                return candidate
            def walk(blob, label, rel, depth=0):
                if depth > 12:
                    raise ValueError("중첩 VIV 깊이가 12단계를 초과했습니다.")
                entries, meta = parse_viv(blob)
                totals["viv"] += 1
                self.log_msg(f"[VIV] {label}: {len(entries)}개 항목 / 헤더 크기 BE={meta['size_be']:,}, LE={meta['size_le']:,}, 실제={len(blob):,}")
                for name, off, size in entries:
                    item = blob[off:off+size]
                    clean = safe_name(name)
                    low = clean.lower()
                    if item[:4] in VIV_MAGIC and recursive:
                        walk(item, f"{label} -> {clean}", rel / Path(clean).stem, depth+1)
                    elif low.endswith(".viv") and recursive and item[:4] in VIV_MAGIC:
                        walk(item, f"{label} -> {clean}", rel / Path(clean).stem, depth+1)
                    elif low.endswith(".fsh") or item[:4] in FSH_MAGIC:
                        totals["fsh"] += 1
                        fsh_name = clean if low.endswith(".fsh") else clean + ".fsh"
                        fsh_dir = dest / "FSH" / rel
                        fsh_dir.mkdir(parents=True, exist_ok=True)
                        target = unique_path(fsh_dir, fsh_name)
                        target.write_bytes(item)
                        self.log_msg(f"[FSH 저장] {target.relative_to(dest)} ({len(item):,} bytes, {item[:4]!r})")
                        if do_bmp:
                            try:
                                bmp_dir = dest / "BMP"
                                bmp_dir.mkdir(parents=True, exist_ok=True)
                                converted = parse_shpf_to_bmps(item, Path(fsh_name).stem, bmp_dir)
                                totals["bmp"] += len(converted)
                                for outname in converted: self.log_msg(f"[BMP 변환] {outname}")
                            except Exception as ex:
                                self.log_msg(f"[BMP 미변환] {fsh_name}: {ex}")
                    else:
                        continue
            for i,path in enumerate(files,1):
                try:
                    walk(path.read_bytes(), path.name, Path(path.stem))
                except Exception as ex:
                    totals["errors"] += 1
                    self.log_msg(f"[오류] {path}: {ex}")
            report = ["NBA Live 04 VIV/FSH 추출 결과", f"VIV 처리: {totals['viv']}", f"FSH 추출: {totals['fsh']}", f"BMP 변환: {totals['bmp']}", f"오류: {totals['errors']}", "", "참고: SHPI는 DXT1/DXT3 항목만 BMP로 변환하며, 지원하지 않는 형식/압축 항목은 로그에 표시합니다."]
            (dest/"추출_결과.txt").write_text("\n".join(report), encoding="utf-8")
            self.q.put(("done", totals))
        except Exception as ex:
            self.q.put(("fatal", str(ex)))

    def _poll(self):
        try:
            while True:
                kind, value = self.q.get_nowait()
                if kind == "log":
                    self.log.configure(state="normal"); self.log.insert("end", value+"\n"); self.log.see("end"); self.log.configure(state="disabled")
                    self.status.set(value[:120])
                elif kind == "done":
                    self.progress.stop(); self.running=False; self.start_btn.configure(state="normal")
                    self.status.set("완료")
                    messagebox.showinfo("완료", f"VIV {value['viv']}개 처리\nFSH {value['fsh']}개 추출\nBMP {value['bmp']}개 변환\n오류 {value['errors']}개")
                elif kind == "fatal":
                    self.progress.stop(); self.running=False; self.start_btn.configure(state="normal")
                    messagebox.showerror("실행 오류", value)
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
