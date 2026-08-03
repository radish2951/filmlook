# spektrafilm のデータ資産（CC BY-SA 4.0）を TS アプリ用に焼き出す
# 実行: uv run --project <spektrafilm リポジトリ> python scripts/bake-data.py <spektrafilm リポジトリ>
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

AGX = Path(sys.argv[1])
sys.path.insert(0, str(AGX / "src"))

from spektrafilm.config import SPECTRAL_SHAPE, STANDARD_OBSERVER_CMFS  # noqa: E402
from spektrafilm.model.illuminants import standard_illuminant  # noqa: E402
from spektrafilm.model.color_filters import custom_dichroic_filters  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "src" / "film" / "data"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "profiles").mkdir(exist_ok=True)

FILMS = ["kodak_portra_400", "kodak_vision3_250d", "kodak_ektachrome_100",
         "kodak_gold_200", "kodak_portra_160"]
PAPERS = ["kodak_portra_endura", "kodak_2383", "kodak_supra_endura"]

for name in FILMS + PAPERS:
    shutil.copy(AGX / "src/spektrafilm/data/profiles" / f"{name}.json",
                OUT / "profiles" / f"{name}.json")

shutil.copy(AGX / "SPEKTRAFILM_LICENSE.txt", OUT / "SPEKTRAFILM_LICENSE.txt")
shutil.copy(AGX / "src/spektrafilm/data/filters/neutral_print_filters.json",
            OUT / "neutral_print_filters.json")

common = {
    "wavelengths": SPECTRAL_SHAPE.wavelengths.tolist(),
    "cmfs": np.asarray(STANDARD_OBSERVER_CMFS[:]).tolist(),
    "illuminants": {
        name: np.asarray(standard_illuminant(name)).tolist()
        for name in ["D50", "D55", "D65", "TH-KG3", "K75P"]
    },
    "dichroic_filters_cmy": custom_dichroic_filters.filters.tolist(),
}
(OUT / "common.json").write_text(json.dumps(common))

# スペクトルアップサンプリング LUT (tc 格子 → 分光, float16 → float32 raw)
lut = np.load(AGX / "src/spektrafilm/data/luts/spectral_upsampling/irradiance_xy_tc.npy")
lut = np.ascontiguousarray(lut, dtype=np.float32)
with open(OUT / "spectra_lut.bin", "wb") as f:
    f.write(struct.pack("<3i", *lut.shape))
    f.write(lut.tobytes())

print("baked:", OUT)
print("lut shape:", lut.shape)
