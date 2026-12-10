from pathlib import Path

data = Path("zyilgau.fsh").read_bytes()
print("파일 크기:", len(data))
for off in range(0, min(len(data), 96), 16):
  chunk = data[off : off + 16]
  print(f"{off:04X}: " + " ".join(f"{b:02X}" for b in chunk))