# spektrafilm で PPM を既定パラメータ処理（TS 版との視覚比較用）
import sys
from pathlib import Path

import numpy as np

AGX = Path(sys.argv[1])
sys.path.insert(0, str(AGX / "src"))

from spektrafilm import init_params, simulate  # noqa: E402


def read_ppm(p):
    with open(p, "rb") as f:
        assert f.readline().strip() == b"P6"
        w, h = map(int, f.readline().split())
        f.readline()
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(h, w, 3)


def srgb_decode(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def write_ppm(p, u8):
    h, w, _ = u8.shape
    with open(p, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        f.write(u8.astype(np.uint8).tobytes())


img = srgb_decode(read_ppm(sys.argv[2]) / 255.0)
params = init_params()
params.io.input_color_space = "sRGB"
params.io.input_cctf_decoding = False
params.camera.film_format_mm = 35
out = simulate(img, params)
write_ppm(sys.argv[3], np.clip(out, 0, 1) * 255 + 0.5)
print("saved", sys.argv[3])
