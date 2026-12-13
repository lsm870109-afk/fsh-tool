#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NBA Live 06  .viv / .ebo (선수·코치·심판 모델)  →  .obj  (+ 텍스처 PNG, .mtl)
   사용:  python NBA06_EBO를_OBJ로.py  입력(.viv 또는 .ebo)  출력폴더
   · viv 안의 모든 .ebo 중 '점·면 버퍼'가 있는 것(lodA/lodC/lodR/lodS …)을 각각 OBJ 로 만든다.
   · morph 만 들어 있는 ebo(thickA, skinnyC, mediumA …)는 모양이 아니라 '체형 변형값'이라 OBJ 로 만들지 않는다.
   · 확인된 것: 점/UV/법선 버퍼 위치, 면은 삼각형 띠(strip), 일부 모양은 -1~1 로 정규화되어 BoundingInfo 로 되돌려야 실제 크기.
   · 확인 못 한 것: 좌우(핸디드) 방향, 텍스처 UV 의 세로 뒤집힘(여기서는 V=1-v 로 내보냄), 모양 이름의 100% 정확성.
"""
import sys, os, struct, argparse, importlib.util
from pathlib import Path
from collections import defaultdict, deque
import numpy as np

HERE = Path(__file__).resolve().parent
def _load(fn, name):
    spec = importlib.util.spec_from_file_location(name, HERE / fn); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
PM = _load("NBA06_포트릿_BIG모듈.py", "prt_big")
PK = _load("NBA06_유니폼_포장.py", "uni_pack")

def load(raw):
    return PM.refdec(raw) if raw[1] == 0xFB else raw

def parse(u):
    g = lambda f, o: struct.unpack('<' + f, u[o:o + struct.calcsize(f)])[0]
    assert u[:4] == b'EBO\0', "EBO 가 아닙니다"
    chunksOff, usdOff, stringsOff = g('I', 16), g('I', 20), g('I', 32)
    nch, nusd, nstr = g('H', 36), g('H', 38), g('H', 44)
    pos = stringsOff + 4; rel = {}; strs = []
    for _ in range(nstr):
        e = u.index(b'\0', pos); s = u[pos:e].decode('latin1'); rel[pos - stringsOff] = s; strs.append(s); rl = len(s) + 1; pos += rl + (rl & 1)
    usd = [rel.get(g('I', usdOff + 4 * k), '?') for k in range(nusd)]
    cur = chunksOff; ch = []
    for c in range(nch):
        tc, rt, ctype, csz = g('H', cur + 2), g('I', cur + 4), g('I', cur + 8), g('I', cur + 16)
        toc = []
        for t in range(tc):
            to = cur + rt + t * 16; rd = struct.unpack('<i', u[to + 12:to + 16])[0]
            toc.append((usd[g('H', to + 2)], g('I', to + 4), to + rd))
        ch.append(dict(off=cur, size=csz, ctype=ctype, toc=toc)); cur += csz
    return dict(chunks=ch, rel=rel, strs=strs)

def _groups(u, e):
    """구역(ctype 3) 안의 (점 버퍼들, 면 버퍼) 묶음"""
    G = []
    for ci, c in enumerate(e['chunks']):
        if c['ctype'] != 3: continue
        t = c['toc']; vb = []; ib = None; i = 0
        while i < len(t):
            nm = t[i][0]
            if nm == 'PCVertexBuffer': vb.append(t[i + 1]); i += 2; continue
            if nm == 'PCIndexBuffer': ib = t[i + 1]; i += 2; continue
            if nm == 'PCDataBuffers':
                if ib is not None or vb: G.append(dict(chunk=ci, vb=vb, ib=ib))
                vb = []; ib = None
            i += 1
        if ib is not None or vb: G.append(dict(chunk=ci, vb=vb, ib=ib))
    return G

def _meta(u, e, ci):
    """ctype 3 구역 바로 앞 두 칸 = 모양 정보 구역. → (모양 이름, [재질/텍스처 이름...], BoundingInfo(min,max))"""
    if ci < 2 or e['chunks'][ci - 2]['ctype'] != 1: return None, [], None
    name = None; assets = []; bb = None
    for t in e['chunks'][ci - 2]['toc']:
        if t[0] == 'Geometry':
            name = e['rel'].get(struct.unpack('<I', u[t[2] + 16:t[2] + 20])[0])
        elif t[0] == 'AssetName':
            assets.append(e['rel'].get(struct.unpack('<I', u[t[2]:t[2] + 4])[0]))
        elif t[0] == 'BoundingInfo':
            v = np.frombuffer(u, '<f4', 6, t[2]); bb = (v[:3].astype(np.float64), v[3:].astype(np.float64))
    return name, assets, bb

def _read(u, g):
    bufs = []
    for nm, cnt, off in g['vb']:
        w = 3 if nm == 'Float3' else 2 if nm == 'Float2' else 4
        bufs.append((nm, cnt, np.frombuffer(u, '<f4', cnt * w, off).reshape(cnt, w)))
    idx = np.frombuffer(u, '<i2', g['ib'][1], g['ib'][2]).astype(np.int32) if g['ib'] else np.zeros(0, np.int32)
    return bufs, idx

def strip_tris(idx):
    T = []
    for k in range(len(idx) - 2):
        a, b, c = int(idx[k]), int(idx[k + 1]), int(idx[k + 2])
        if a == b or b == c or a == c: continue
        T.append([a, c, b] if k % 2 else [a, b, c])
    return T

def unify(T):
    """이웃 삼각형끼리 방향(감는 순서)이 같아지게 정리 (띠 이음매에서 어긋난 것 보정)"""
    ed = defaultdict(list)
    for i, t in enumerate(T):
        for k in range(3): ed[frozenset((t[k], t[(k + 1) % 3]))].append(i)
    seen = [False] * len(T)
    for s in range(len(T)):
        if seen[s]: continue
        seen[s] = True; q = deque([s])
        while q:
            i = q.popleft()
            for k in range(3):
                a, b = T[i][k], T[i][(k + 1) % 3]
                for j in ed[frozenset((a, b))]:
                    if j == i or seen[j]: continue
                    if any((T[j][m], T[j][(m + 1) % 3]) == (a, b) for m in range(3)): T[j][1], T[j][2] = T[j][2], T[j][1]
                    seen[j] = True; q.append(j)
    return T

def _is_normalized(chunk_groups_P):
    P = np.concatenate(chunk_groups_P)
    return (np.abs(P).max() <= 1.0001) and (P.max(0) >= 0.97).all() and (P.min(0) <= -0.97).all()

def convert(raw_ebo, stem, mtl_name=None, flip_v=True):
    u = load(raw_ebo); e = parse(u); G = _groups(u, e)
    by_chunk = defaultdict(list)
    for g in G: by_chunk[g['chunk']].append(g)
    L = ['# %s  — NBA Live 06 EBO → OBJ' % stem]
    if mtl_name: L.append('mtllib ' + mtl_name)
    rep = []; base = 0; mats = set(); cnt = defaultdict(int)
    for ci, gl in sorted(by_chunk.items()):
        name, assets, bb = _meta(u, e, ci)
        data = [(_read(u, g)) for g in gl]
        norm = bb is not None and _is_normalized([d[0][0][2].astype(np.float64) for d in data if d[0]])
        for gi, (bufs, idx) in enumerate(data):
            if not bufs or len(idx) < 3: continue
            P = bufs[0][2].astype(np.float64)
            f3n = [b for b in bufs if b[0] == 'Float3']
            if len(f3n) == 1 and np.abs(np.linalg.norm(P, axis=1) - 1).max() < 1e-4:
                # 점이 전부 길이 1 = 위치가 아니라 법선 방향 값. 실제 위치는 이 파일 안에 없음(런타임에 따로 계산되는 듯)
                rep.append(((name or 'shape%02d' % ci) + '_위치없음(건너뜀)', len(P), 0, False, False, False)); continue
            if norm: P = (bb[0] + bb[1]) / 2 + P * (bb[1] - bb[0]) / 2
            f3 = [b for b in bufs if b[0] == 'Float3']; f2 = [b for b in bufs if b[0] == 'Float2']
            N = f3[1][2] if len(f3) >= 2 and abs(np.linalg.norm(f3[1][2], axis=1).mean() - 1) < 0.05 else None
            UV = f2[0][2].astype(np.float64).copy() if f2 else None
            if UV is not None and flip_v: UV[:, 1] = 1 - UV[:, 1]
            T = unify(strip_tris(idx)); Ta = np.array(T)
            a, b, c = P[Ta[:, 0]], P[Ta[:, 1]], P[Ta[:, 2]]; fn = np.cross(b - a, c - a)
            if N is not None: out = ((fn * (N[Ta[:, 0]] + N[Ta[:, 1]] + N[Ta[:, 2]])).sum(1) > 0).mean() > 0.5
            else: out = (fn * ((a + b + c) / 3 - P.mean(0))).sum() > 0                 # 법선이 없으면 중심에서 바깥쪽을 앞면으로
            if not out: Ta = Ta[:, [0, 2, 1]]
            base_name = name or 'shape%02d' % ci; asset = assets[gi] if gi < len(assets) else None
            gname = base_name + ('_' + asset if asset else ('_%d' % (gi + 1) if len(data) > 1 else ''))
            cnt[gname] += 1
            if cnt[gname] > 1: gname += '_%d' % cnt[gname]
            L.append('o ' + gname)
            if asset: L.append('usemtl ' + asset); mats.add(asset)
            L += ['v %.5f %.5f %.5f' % tuple(p) for p in P]
            if UV is not None: L += ['vt %.5f %.5f' % tuple(t) for t in UV]
            if N is not None: L += ['vn %.5f %.5f %.5f' % tuple(x) for x in N]
            for t in Ta:
                f = []
                for i in t:
                    j = base + int(i) + 1
                    f.append('%d/%s/%s' % (j, j if UV is not None else '', j if N is not None else '') if (UV is not None or N is not None) else str(j))
                L.append('f ' + ' '.join(f))
            rep.append((gname, len(P), len(Ta), norm, N is not None, UV is not None)); base += len(P)
    return '\n'.join(L) + '\n', rep, mats

def has_geometry(raw):
    try:
        u = load(raw); return bool(_groups(u, parse(u)))
    except Exception: return False

def export_textures(entries, out_dir):
    """viv 안의 .fsh 첫 이미지를 PNG 로. 이름은 fsh 파일 이름. → {이름: 경로}"""
    from PIL import Image
    made = {}
    for n, d in entries:
        if not n.lower().endswith('.fsh'): continue
        try:
            raw = bytes(d); f = PM.refdec(raw) if raw[1] == 0xFB else raw
            es = PK.fsh_entries(f)
            for tag, _, _ in es:
                t = PK.tex_info(f, tag)
                if t['fmt'] == 0x7D: a = np.frombuffer(f, np.uint8, t['W'] * t['H'] * 4, t['ds']).reshape(t['H'], t['W'], 4)[..., [2, 1, 0, 3]]
                else: rgb = PK.read_rgb(f, tag); a = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
                nm = n[:-4] + ('' if len(es) == 1 else '_' + tag.replace(':', '_'))
                Image.fromarray(np.ascontiguousarray(a), 'RGBA').save(Path(out_dir) / (nm + '.png')); made[nm] = nm + '.png'
        except Exception as ex:
            print('  (텍스처 건너뜀 %s: %s)' % (n, ex))
    return made

def main(argv=None):
    ap = argparse.ArgumentParser(description="NBA Live 06 viv/ebo → obj")
    ap.add_argument('src'); ap.add_argument('out'); ap.add_argument('--no-flip-v', action='store_true', help="UV 의 V 를 뒤집지 않음")
    ap.add_argument('--no-tex', action='store_true', help="텍스처 PNG 를 만들지 않음")
    a = ap.parse_args(argv); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    src = Path(a.src); raw = src.read_bytes()
    if raw[:4] == b'BIGF':
        entries, _ = PK.read_viv(raw); ebos = [(n, bytes(d)) for n, d in entries if n.lower().endswith('.ebo')]
    else: entries = []; ebos = [(src.name, raw)]
    tex = {} if (a.no_tex or not entries) else export_textures(entries, out)
    for n, d in ebos:
        if not has_geometry(d): print('건너뜀(점·면 없음: 체형 변형값 등):', n); continue
        stem = Path(n).stem
        text, rep, mats = convert(d, stem, stem + '.mtl', not a.no_flip_v)
        (out / (stem + '.obj')).write_text(text, encoding='utf-8')
        m = []
        for mt in sorted(mats):
            m.append('newmtl %s\nKd 1 1 1' % mt)
            pick = tex.get(mt) or next((v for k, v in sorted(tex.items()) if k.endswith('_' + mt) or k == mt or k.startswith(mt)), None)
            if pick: m.append('map_Kd %s' % pick)
            m.append('')
        (out / (stem + '.mtl')).write_text('\n'.join(m), encoding='utf-8')
        print('%s: 모양 %d개, 점 %d, 면 %d' % (n, len(rep), sum(r[1] for r in rep), sum(r[2] for r in rep)))
        for r in rep: print('   %-28s 점%5d 면%5d %s%s%s' % (r[0], r[1], r[2], '정규화복원 ' if r[3] else '', '법선 ' if r[4] else '', 'UV' if r[5] else ''))

if __name__ == '__main__':
    main()
