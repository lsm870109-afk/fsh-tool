# -*- coding: utf-8 -*-
"""
NBA Live 06 코치 LOD / 변형 패치 (nbalive06.exe 의 기본값 두 개를 바꾼다)
  --lod0     r_forceCoachLOD 기본값 -1(자동) → 0   (코치를 항상 LOD 0 모델로 그림. 멀리서 모델이 바뀌며 꼬이는 것을 막는 시험)
  --nomorph  r_loadCoachMorph 기본값 1 → 0         (코치 머리·몸 변형(morph) 적용을 끈다)
  --undo     백업(.bak)으로 되돌림
사용:  python NBA06_코치_exe패치.py "C:\\...\\nbalive06.exe" --lod0
- 처음 패치할 때 같은 폴더에 nbalive06.exe.bak 으로 원본을 한 번만 백업한다(이미 있으면 덮지 않음).
- 바꿀 자리는 고정 위치가 아니라 '앞뒤 기계어 패턴'으로 찾는다. 패턴이 정확히 1곳이 아니면(다른 판본) 아무것도 바꾸지 않고 멈춘다.
- 어느 값이 어떻게 동작하는지는 게임에서 직접 확인해야 한다(원본 exe 문자열·코드 읽기로만 찾은 값).
Windows / 파이썬 3 만 사용.
"""
import sys, shutil, argparse
from pathlib import Path

# (이름, 패턴(바꿀 값 앞뒤 포함), 바꿀 값이 패턴 안에서 시작하는 위치, 원래 값, 새 값)
PATCHES = {
    "lod0": ("r_forceCoachLOD 기본값", bytes.fromhex("c705b840cb00ffffffffe8"), 6, bytes.fromhex("ffffffff"), bytes.fromhex("00000000")),
    "nomorph": ("r_loadCoachMorph 기본값", bytes.fromhex("c6050c3ecb0001e8"), 6, bytes.fromhex("01"), bytes.fromhex("00")),
}

def find_one(d, pat):
    hits, i = [], d.find(pat)
    while i != -1:
        hits.append(i); i = d.find(pat, i + 1)
    return hits

def main():
    ap = argparse.ArgumentParser(description="NBA Live 06 코치 LOD/morph 패치")
    ap.add_argument("exe"); ap.add_argument("--lod0", action="store_true"); ap.add_argument("--nomorph", action="store_true"); ap.add_argument("--undo", action="store_true")
    a = ap.parse_args(); p = Path(a.exe); bak = p.with_name(p.name + ".bak")
    if not p.exists(): sys.exit("파일이 없습니다: " + str(p))
    if a.undo:
        if not bak.exists(): sys.exit("백업이 없습니다: " + str(bak))
        shutil.copyfile(bak, p); print("원래대로 되돌렸습니다:", p); return
    if not (a.lod0 or a.nomorph): sys.exit("--lod0 또는 --nomorph 중 하나 이상을 지정하세요.")
    d = bytearray(p.read_bytes())
    todo = []
    for key in ("lod0", "nomorph"):
        if not getattr(a, key): continue
        name, pat, off, old, new = PATCHES[key]
        hits = find_one(bytes(d), pat)
        if len(hits) != 1:
            # 이미 패치된 파일이면 새 값 패턴이 1곳
            pat2 = pat[:off] + new + pat[off + len(old):]
            if len(find_one(bytes(d), pat2)) == 1: print(f"[{key}] {name}: 이미 패치돼 있습니다."); continue
            sys.exit(f"[{key}] {name}: 바꿀 자리를 정확히 1곳 찾지 못했습니다(찾은 곳 {len(hits)}). 다른 판본의 exe 입니다. 아무것도 바꾸지 않았습니다.")
        todo.append((key, name, hits[0] + off, old, new))
    if not todo: return
    if not bak.exists(): shutil.copyfile(p, bak); print("원본 백업:", bak)
    for key, name, pos, old, new in todo:
        d[pos:pos + len(old)] = new; print(f"[{key}] {name}: 0x{pos:X} 의 {old.hex(' ')} → {new.hex(' ')}")
    p.write_bytes(bytes(d)); print("완료:", p)

if __name__ == "__main__":
    main()
