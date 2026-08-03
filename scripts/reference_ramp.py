# spektrafilm リファレンス: グレーランプを TS 版と同条件で処理して出力を印字
import sys
from pathlib import Path

import numpy as np

AGX = Path(sys.argv[1])
sys.path.insert(0, str(AGX / "src"))

from spektrafilm import init_params, simulate  # noqa: E402

N = 33
evs = np.linspace(-4, 4, N)
lin = 0.184 * 2**evs
lin = np.clip(lin, 0, 1)
# 8bit sRGB 量子化を TS 側と揃える
def srgb_encode(v):
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)
def srgb_decode(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
q = np.round(srgb_encode(lin) * 255) / 255
lin = srgb_decode(q)

image = np.zeros((1, N, 3))
image[0, :, 0] = lin
image[0, :, 1] = lin
image[0, :, 2] = lin

params = init_params()
params.io.input_color_space = "sRGB"
params.io.input_cctf_decoding = False
params.io.output_cctf_encoding = True
params.camera.auto_exposure = False
params.camera.film_format_mm = 35
params.film_render.grain.active = False
params.film_render.halation.active = False
params.film_render.glare.active = False
params.print_render.glare.active = False
params.scanner.unsharp_mask = (0.0, 0.0)
params.debug.deactivate_spatial_effects = True

out = simulate(image, params)
print("EV\tR\tG\tB (sRGB encoded)")
for i in range(N):
    r, g, b = out[0, i]
    print(f"{evs[i]:.2f}\t{r:.4f}\t{g:.4f}\t{b:.4f}")
