# -*- coding: utf-8 -*-
"""
NBA Live 06 선수 포트릿(plyrprts~이름.big) 읽기/만들기 보조 모듈 (GUI 없음)

확인된 구조 (실제 파일 4종 + 'No Portrait Available.zip' 6종을 분석한 결과)
  BIG  : 'BIGF' + LE 전체크기(4) + BE 파일수(4) + BE 헤더크기(4) + [BE off, BE size, 이름\\0]*N
         내부 4개 파일: 이름.apt / 이름.const / 이름.ebo / 이름.fsh  (이름 = 선수 ID 7글자, 모자라면 '_' 채움)
         zip의 blank 파일은 파일 전체가 RefPack(0x10FB)으로 압축돼 있다 → 풀면 같은 BIGF 구조.
  FSH  : 'ShpF', 이미지 1장(태그 "1"), 헤더 32바이트 + 128x128 BGRA(비압축, fmt 0x7D) + 뒤에 48바이트 꼬리
  이름 : BIG 디렉터리의 파일명 4개(대문자 ID) + ebo 끝의 텍스처 이름 "소문자ID+1" 1군데. apt/const/fsh 안에는 ID가 없다.
  → 새 ID 파일 = 틀 BIG 복사 + 이 5곳 이름 치환 + 128x128 픽셀 교체. 오프셋·크기는 그대로 유지(길이 같음).
  검증: 틀(JEHOJAN)에서 HEJONSO를 다시 만들어 실제 HEJONSO.big과 바이트 비교 → 완전 동일.
미확인: 게임이 화면에 보여주는 영역(ebo에 128x112 같은 값이 있으나 확정 못 함), 게임 안 동작.
"""
import struct, re
import numpy as np
from PIL import Image

PIX = 128                      # 포트릿 텍스처 한 변 (실측)
ID_LEN = 7


# ───────── RefPack(QFS) 풀기: 'blank' BIG 같은 압축본용 ─────────
def refdec(b):
    if b[0] != 0x10 or b[1] != 0xFB:
        raise ValueError("RefPack 헤더가 아닙니다.")
    p = 2
    if b[0] & 0x01:
        raise ValueError("4바이트 크기 RefPack은 확인되지 않아 지원하지 않습니다.")
    ln = 3
    out_size = int.from_bytes(b[p:p + ln], "big"); p += ln
    out = bytearray()
    while p < len(b):
        c = b[p]; p += 1
        if c < 0x80:
            c2 = b[p]; p += 1
            nlit = c & 3; ref = ((c & 0x60) << 3) + c2 + 1; rl = ((c & 0x1C) >> 2) + 3
        elif c < 0xC0:
            c2 = b[p]; c3 = b[p + 1]; p += 2
            nlit = c2 >> 6; ref = ((c2 & 0x3F) << 8) + c3 + 1; rl = (c & 0x3F) + 4
        elif c < 0xE0:
            c2, c3, c4 = b[p], b[p + 1], b[p + 2]; p += 3
            nlit = c & 3; ref = ((c & 0x10) << 12) + (c2 << 8) + c3 + 1; rl = ((c & 0x0C) << 6) + c4 + 5
        elif c < 0xFC:
            nlit = ((c & 0x1F) << 2) + 4; ref = 0; rl = 0
        else:
            nlit = c & 3; ref = 0; rl = 0
        out += b[p:p + nlit]; p += nlit
        if rl:
            s = len(out) - ref
            for i in range(rl):
                out.append(out[s + i])
        if c >= 0xFC:
            break
    if len(out) != out_size:
        raise ValueError(f"RefPack 풀기 크기 불일치 {len(out)} != {out_size}")
    return bytes(out)


# ───────── BIGF ─────────
def parse_big(d):
    """→ dict(entries=[(name,off,size)], count, hdr_size, dir_end)"""
    if d[:2] == b"\x10\xfb":
        d = refdec(d)
    if d[:4] != b"BIGF":
        raise ValueError("BIGF 파일이 아닙니다.")
    n = struct.unpack(">I", d[8:12])[0]
    if not 1 <= n <= 64:
        raise ValueError("BIGF 파일 수가 비정상입니다.")
    p = 16; ents = []
    for _ in range(n):
        off, sz = struct.unpack(">II", d[p:p + 8])
        e = d.index(b"\0", p + 8)
        ents.append((d[p + 8:e].decode("latin-1"), off, sz)); p = e + 1
        if off + sz > len(d):
            raise ValueError("BIG 항목이 파일 밖입니다.")
    return d, {"entries": ents, "count": n, "dir_end": p}


def parse_shpf(f):
    n = struct.unpack(">I", f[8:12])[0]; p = 16; r = []
    for _ in range(n):
        off, sz = struct.unpack(">II", f[p:p + 8]); e = f.index(b"\0", p + 8)
        r.append((f[p + 8:e].decode("latin-1"), off, sz)); p = e + 1
    return r


class Portrait:
    """읽어 들인 포트릿 BIG 한 개"""
    def __init__(self, data, path=""):
        self.data, info = parse_big(data)
        self.path = path
        self.entries = info["entries"]
        stems = {n.rsplit(".", 1)[0] for n, _, _ in self.entries}
        if len(stems) != 1:
            raise ValueError("내부 파일 이름(ID)이 서로 다릅니다: %s" % sorted(stems))
        self.id = stems.pop()
        self.ext = {n.rsplit(".", 1)[1].lower(): (o, s) for n, o, s in self.entries}
        for k in ("apt", "const", "ebo", "fsh"):
            if k not in self.ext:
                raise ValueError("내부에 .%s 파일이 없습니다 (포트릿 BIG 구조가 아님)" % k)
        o, s = self.ext["fsh"]; f = self.data[o:o + s]
        if f[:4] != b"ShpF":
            raise ValueError("fsh가 ShpF가 아닙니다.")
        ents = parse_shpf(f)
        if len(ents) != 1:
            raise ValueError("fsh 안 이미지가 1장이 아닙니다 (%d장)." % len(ents))
        tag, eo, _ = ents[0]
        if f[eo] != 0x7D:
            raise ValueError("지원하지 않는 이미지 형식 0x%02X (0x7D=BGRA만 확인됨)" % f[eo])
        rel = struct.unpack("<I", f[eo + 8:eo + 12])[0]
        w, h = struct.unpack("<II", f[eo + 24:eo + 32])
        if w * h * 4 + eo + rel > len(f):
            raise ValueError("픽셀 영역이 fsh 밖입니다.")
        self.w, self.h = w, h
        self.pix_off = o + eo + rel               # 파일 전체 기준 픽셀 시작
        self.tag = tag

    def ebo_name(self):
        """ebo 안쪽 텍스처 이름 위치 (…Geometry\\0\\0 + 7글자 + 태그 + \\0). 못 찾으면 None"""
        o, e = self._rng("ebo"); seg = self.data[o:e]
        m_ = re.search(rb"Geometry\x00\x00([A-Za-z0-9_]{%d})%s\x00" % (ID_LEN, re.escape(self.tag.encode())), seg)
        return (o + m_.start(1), m_.group(1).decode()) if m_ else None

    @property
    def name_ok(self):
        """ebo 안쪽 이름이 ID(소문자)와 같은가. (사용자가 다른 BIG을 틀로 복사해 만든 파일은 다를 수 있다)"""
        r = self.ebo_name()
        return bool(r) and r[1] == self.id.lower()

    def _rng(self, k):
        o, s = self.ext[k]; return o, o + s

    def image(self):
        a = np.frombuffer(self.data, np.uint8, self.w * self.h * 4, self.pix_off).reshape(self.h, self.w, 4)
        return Image.fromarray(a[..., [2, 1, 0, 3]].copy(), "RGBA")

    def info(self):
        L = ["ID: %s" % self.id, "전체 %d바이트" % len(self.data)]
        for n, o, s in self.entries:
            L.append("  %-16s 위치 %-6d 크기 %d" % (n, o, s))
        L.append("이미지: %dx%d BGRA 비압축 (태그 '%s'), ID 문자열 검사: %s" % (self.w, self.h, self.tag, "정상" if self.name_ok else "이상"))
        return "\n".join(L)


# ───────── 이미지 변환 ─────────
def to_portrait_rgba(im, size=PIX, fit="stretch"):
    """임의 이미지 → size×size RGBA. 알파는 미리 곱해서 줄인 뒤 되돌려, 가장자리에 검은/흰 테두리가 안 생기게 한다.
    fit: 'stretch'(정사각 칸 전체) | 'contain'(비율 유지, 빈곳 투명)"""
    im = im.convert("RGBA")
    if im.size == (size, size):
        return im                              # 이미 128x128이면 손대지 않는다(1:1, 압축/보정 없음)
    if fit == "contain":
        s = max(im.size); cv = Image.new("RGBA", (s, s), (255, 255, 255, 0))
        cv.paste(im, ((s - im.width) // 2, (s - im.height) // 2)); im = cv
    a = np.asarray(im, np.float32)
    al = a[..., 3:4] / 255.0
    pm = Image.fromarray(np.dstack([a[..., :3] * al, a[..., 3:4]]).clip(0, 255).astype(np.uint8), "RGBA")
    if pm.size != (size, size):
        pm = pm.resize((size, size), Image.LANCZOS)
    p = np.asarray(pm, np.float32); al = p[..., 3:4] / 255.0
    rgb = np.where(al > 0, p[..., :3] / np.maximum(al, 1e-6), 255.0)       # 투명 칸은 흰색 (틀과 동일)
    return Image.fromarray(np.dstack([rgb, p[..., 3:4]]).clip(0, 255).round().astype(np.uint8), "RGBA")


def valid_id(s):
    return bool(re.fullmatch(r"[A-Za-z0-9_]{%d}" % ID_LEN, s or ""))


def norm_id(s):
    """사용자가 적은 ID를 7글자 대문자로 (모자라면 '_' 채움). 7글자 초과/이상한 글자면 None"""
    s = (s or "").strip().upper()
    if not s or len(s) > ID_LEN or not re.fullmatch(r"[A-Z0-9_]+", s):
        return None
    return s.ljust(ID_LEN, "_")


# ───────── 만들기 ─────────
def replace_image(p, rgba):
    """Portrait p 의 픽셀만 바꾼 새 BIG 바이트 (나머지 바이트는 원본 그대로)"""
    im = rgba if rgba.size == (p.w, p.h) else to_portrait_rgba(rgba, p.w)
    a = np.asarray(im.convert("RGBA"), np.uint8)[..., [2, 1, 0, 3]]
    b = bytearray(p.data)
    b[p.pix_off:p.pix_off + p.w * p.h * 4] = a.tobytes()
    return bytes(b)


def make_big(tpl, new_id, rgba):
    """틀 Portrait + 새 ID + 이미지 → 새 BIG 바이트.
    틀의 ID와 같은 길이(7)여야 한다. 이름 치환은 apt/const/ebo 안에서만, 헤더 이름은 별도로 바꾼다."""
    new_id = norm_id(new_id)
    if new_id is None:
        raise ValueError("ID는 영문/숫자/_ 7글자 이하여야 합니다.")
    old = tpl.id
    if len(old) != len(new_id):
        raise ValueError("틀 ID(%s)와 길이가 다릅니다." % old)
    d = bytearray(replace_image(tpl, rgba))
    r = tpl.ebo_name()                       # ebo 안쪽 이름 = 소문자 ID (게임이 만든 파일 5종 모두 이렇다)
    if r:
        d[r[0]:r[0] + ID_LEN] = new_id.lower().encode()
    # 헤더(디렉터리)의 이름
    _, info = parse_big(bytes(d))
    p = 16
    for _ in range(info["count"]):
        e = d.index(b"\0", p + 8); nm = bytes(d[p + 8:e])
        d[p + 8:e] = nm.replace(old.encode(), new_id.encode()); p = e + 1
    assert len(d) == len(tpl.data)
    return bytes(d)


def load_template(path_or_bytes):
    d = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else open(path_or_bytes, "rb").read()
    return Portrait(bytes(d), path=str(path_or_bytes) if isinstance(path_or_bytes, str) else "")


def out_name(pid):
    return "plyrprts~%s.big" % norm_id(pid)
