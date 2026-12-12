# -*- coding: utf-8 -*-
"""
06 로스터/선택 화면용 UI 저지 BIG (jerseys<코드><코드>_home.big / _away.big) 에 팀색·팀명을 입힌다.
구조(확인): BIGF 4개 파일 <cc>_<home|away>.apt/.const/.ebo/.fsh. fsh 는 BGRA(0x7D) 11장 = 256x256 옷(태그 34) + 64x64 번호 0~9(태그 1,4,7,…,28).
이름이 들어 있는 곳: BIG 디렉터리 4개 + ebo 안의 텍스처 이름 "<cc>_<home|away><태그>" 들. 같은 길이로 치환한다.
홈 번호는 초록 → 팀색, 원정 번호는 흰색이라 그대로. 옷 그림은 초록 → 팀색 후 팀명 글자를 지우고 다시 쓴다(NBA04to06_유니폼_팀명.py 재사용).
"""
import sys, struct, importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
HERE = Path(__file__).resolve().parent
def _load(fn, name):
    spec = importlib.util.spec_from_file_location(name, HERE / fn); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
PK = _load("NBA06_유니폼_포장.py", "pk"); NM = _load("NBA04to06_유니폼_팀명.py", "nm"); PM = PK.PM

JERSEY_TAG = "34"; DIGIT_TAGS = ["1", "4", "7", "10", "13", "16", "19", "22", "25", "28"]
UI_BOX = (72, 82, 186, 134)         # 256x256 옷에서 팀명이 들어갈 자리
UI_DETECT = (68, 82, 190, 136)      # 기존 글자(Tsukubu)와 번짐을 찾는 사각형(옆 판넬은 밖)
UI_THR, UI_GROW = 24, 3

def make_ui_big(big_bytes, new_cc, role, target, name_kind, name_arg, fill=None, outline=None):
    d, info = PM.parse_big(big_bytes)
    ents = info["entries"]; old = ents[0][0].rsplit(".", 1)[0]            # 예: bo_home
    new = "%s_%s" % (new_cc, role)
    if len(old) != len(new): raise ValueError("이름 길이가 다릅니다 %s → %s" % (old, new))
    seg = {n.rsplit(".", 1)[1]: (o, s) for n, o, s in ents}
    fo, fs_ = seg["fsh"]; f = bytes(d[fo:fo + fs_])
    # 옷
    rgb = PK.read_rgb(f, JERSEY_TAG)
    rgb, _ = PK.recolor_rgb(rgb, target)
    e, _ = NM.erase_name(rgb, UI_DETECT, thr=UI_THR, grow=UI_GROW, edge_rule=False)
    if name_kind == "draw": e = NM.draw_name(e, name_arg, box=UI_BOX, fill=fill, outline=outline, ow=2)
    else: e = NM.paste_text(e, name_arg, box=UI_BOX, max_w=96, max_h=40)
    f = PK.write_bgra_rgb(f, JERSEY_TAG, e)
    # 번호 (초록일 때만)
    for t in DIGIT_TAGS:
        r, m = PK.recolor_rgb(PK.read_rgb(f, t), target)
        if (m > 0.5).any(): f = PK.write_bgra_rgb(f, t, r)
    out = bytearray(d)                                   # 제자리 교체: 위치·크기 그대로
    assert len(f) == fs_; out[fo:fo + fs_] = f
    eo, es_ = seg["ebo"]; out[eo:eo + es_] = bytes(out[eo:eo + es_]).replace(old.encode(), new.encode())
    de = info["dir_end"]; out[16:de] = bytes(out[16:de]).replace(old.encode(), new.encode())     # 디렉터리 이름 4개
    assert len(out) == len(d)
    return bytes(out)
