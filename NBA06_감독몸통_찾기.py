# -*- coding: utf-8 -*-
"""NBA Live 06 — 게임 폴더에서 '감독 몸통/머리 메시'가 들어 있을 만한 파일 찾기 (읽기만 함, 아무것도 고치지 않음)

왜 만들었나:
  감독 몸통(점 909개, 51개)과 머리(점 735개)는 xcoacmn.viv 안에서 위치값이 없는(방향값뿐인) 형태로 들어 있다.
  진짜 위치가 다른 폴더·다른 파일에 있는지 확인하려고, 폴더 전체의 .viv / .big / .ebo 안을 훑어서
    1) 모양 이름이 BaseCoach / headAShape / coach 로 시작하는 ebo
    2) 점 개수가 909, 51, 735 인 모양
  을 목록으로 뽑는다. (경기장 지붕 등 우연히 개수가 같은 것도 나오므로 '이름'과 '위치 있음' 표시를 같이 본다.)

쓰는 법:
  python NBA06_감독몸통_찾기.py  게임폴더        (또는 폴더를 이 파일 위로 끌어다 놓기)
  결과는 화면과, 이 스크립트 옆의 '감독몸통_찾기_결과.txt' 에 저장된다.
  NBA06_EBO를_OBJ로.py 등 같은 폴더의 다른 모듈을 불러오므로 fsh-tool 폴더 안에서 실행할 것.
"""
import sys, os, importlib.util, traceback
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def _pause():
    try: input('\n엔터를 누르면 닫힙니다')
    except Exception: pass


def _fail(msg):
    text = msg + '\n\n' + traceback.format_exc()
    print(text)
    try: (HERE / '감독몸통_찾기_오류.txt').write_text(text, encoding='utf-8')
    except Exception: pass
    _pause(); sys.exit(1)


try:
    import numpy as np
    spec = importlib.util.spec_from_file_location('ebo_obj', HERE / 'NBA06_EBO를_OBJ로.py')
    M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
    PK = M.PK
except Exception:
    _fail('시작하지 못했습니다. 같은 폴더에 NBA06_EBO를_OBJ로.py, NBA06_포트릿_BIG모듈.py, NBA06_유니폼_포장.py 가 같이 있는지, '
          'numpy 가 설치되어 있는지 확인하세요. (아래는 오류 내용)')
WANT_COUNTS = {909, 51, 735}
WANT_NAMES = ('BaseCoach', 'headAShape', 'ReflectCoach')


def scan_ebo(u, label, out):
    try:
        e = M.parse(u); groups = M._groups(u, e)
    except Exception:
        return
    for g in groups:
        try:
            name = M._meta(u, e, g['chunk'])[0] or ''
            sizes = []
            for nm, c, o in g['vb']:
                sizes.append((nm, c // 12 if nm == 'i8' else c))
            cnt = sizes[0][1] if sizes else 0
            hit_cnt = any(n in WANT_COUNTS for _, n in sizes)
            hit_name = name.startswith(WANT_NAMES) or 'coach' in label.lower()
            if not (hit_cnt or hit_name):
                continue
            # 위치가 있는지: 첫 Float3 의 길이가 전부 1 이면 방향값(위치 아님)
            pos = '?'
            nm0, c0, o0 = g['vb'][0]
            if nm0 in ('Float3', 'i8') and (nm0 == 'Float3' or c0 % 12 == 0):
                c0 = c0 if nm0 == 'Float3' else c0 // 12
                X = np.frombuffer(u, '<f4', c0 * 3, o0).reshape(c0, 3)
                pos = '방향값뿐(위치없음)' if np.abs(np.linalg.norm(X, axis=1) - 1).max() < 1e-4 else '위치있음'
            why = ('이름' if hit_name else '') + ('+' if hit_name and hit_cnt else '') + ('점개수' if hit_cnt else '')
            out.append('%-60s %-22s 점 %-5d %-16s [%s]' % (label, name, cnt, pos, why))
        except Exception:
            continue


def scan_file(path, out):
    try:
        raw = path.read_bytes()
    except Exception:
        return
    suf = path.suffix.lower()
    if raw[:4] == b'BIGF':
        try:
            ents, _ = PK.read_viv(raw)
        except Exception:
            return
        for n, d in ents:
            if n.lower().endswith('.ebo'):
                try:
                    scan_ebo(M.load(bytes(d)), '%s : %s' % (path, n), out)
                except Exception:
                    pass
    elif suf == '.ebo':
        try:
            scan_ebo(M.load(raw), str(path), out)
        except Exception:
            pass


def main():
    if len(sys.argv) > 1:
        root = Path(' '.join(sys.argv[1:]).strip().strip('"'))
    else:
        root = Path(input('게임 폴더 경로를 입력(또는 폴더를 끌어다 놓고 엔터): ').strip().strip('"'))
    if not root.is_dir():
        print('폴더가 아닙니다(폴더를 끌어다 놓으세요):', root); return
    out = []; n = 0
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.suffix.lower() in ('.viv', '.big', '.ebo'):
            n += 1; scan_file(p, out)
            if n % 50 == 0: print('...', n, '개 확인')
    head = ['# 감독 몸통/머리 후보 찾기 — %s (파일 %d개 확인)' % (root, n),
            '# "위치있음" 인 코치 이름의 모양이 xcoacmn.viv 밖에서 나오면 그게 단서', '']
    text = '\n'.join(head + (out or ['(해당 없음)']))
    print(text)
    (HERE / '감독몸통_찾기_결과.txt').write_text(text, encoding='utf-8')
    print('\n저장:', HERE / '감독몸통_찾기_결과.txt')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        _fail('실행 중 오류가 났습니다. (아래는 오류 내용)')
    _pause()
