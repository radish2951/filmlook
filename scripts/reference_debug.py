# ミッドグレー1画素の中間値をリファレンス実装の関数で直接ダンプする
import sys
from pathlib import Path

import numpy as np

AGX = Path(sys.argv[1])
sys.path.insert(0, str(AGX / "src"))

from spektrafilm.profiles.io import load_profile  # noqa: E402
from spektrafilm.utils.spectral_upsampling import (  # noqa: E402
    compute_hanatos2025_tc_lut,
    rgb_to_raw_hanatos2025,
)
from spektrafilm.profiles.io import Hanatos2025SensitivityAdaptation  # noqa: E402
from spektrafilm.model.develop import compute_density_spectral, develop  # noqa: E402
from spektrafilm.model.illuminants import standard_illuminant  # noqa: E402
from spektrafilm.model.color_filters import color_enlarger  # noqa: E402
from spektrafilm.model.develop import develop_print_morph  # noqa: E402
from spektrafilm.runtime.params_schema import DirCouplersParams, GrainParams  # noqa: E402
from spektrafilm.utils.conversions import density_to_light  # noqa: E402
from spektrafilm.utils.io import read_neutral_print_filters  # noqa: E402
from spektrafilm.config import STANDARD_OBSERVER_CMFS  # noqa: E402
from opt_einsum import contract  # noqa: E402

film = load_profile("kodak_portra_400")
paper = load_profile("kodak_portra_endura")

sens = np.nan_to_num(10 ** np.asarray(film.data.log_sensitivity))
adapt = film.hanatos2025_adaptation()
adapt.apply_window = True
adapt.apply_surface = False
adapt.spectral_gaussian_blur = 0.0
tc_lut = compute_hanatos2025_tc_lut(sens, adapt)
print("tc_lut shape", tc_lut.shape)

rgb = np.array([[[0.184, 0.184, 0.184]]])
raw = rgb_to_raw_hanatos2025(rgb, sens, color_space="sRGB",
                             apply_cctf_decoding=False,
                             reference_illuminant=film.info.reference_illuminant,
                             tc_lut=tc_lut)
print("raw midgray:", raw.flatten())

log_raw = np.log10(np.fmax(raw, 0) + 1e-10)
grain = GrainParams(active=False)
dc = DirCouplersParams()
density = develop(log_raw, 10.0, np.asarray(film.data.log_exposure),
                  np.asarray(film.data.density_curves),
                  np.asarray(film.data.density_curves_layers),
                  dc, grain, film.info.type)
print("density_cmy (DIR, normalized curves):", density.flatten())

# プリント
neutral = read_neutral_print_filters()["kodak_portra_endura"]["TH-KG3"]["kodak_portra_400"]
print("neutral CC (C,M,Y):", neutral)
enlarger_light = color_enlarger(standard_illuminant("TH-KG3"), np.array(neutral))
paper_sens = np.nan_to_num(10 ** np.asarray(paper.data.log_sensitivity))

density_spectral = compute_density_spectral(
    np.asarray(film.data.channel_density), density,
    base_density=np.asarray(film.data.base_density))
light = density_to_light(density_spectral, enlarger_light)
raw_print = contract("ijk, kl->ijl", light, paper_sens)
print("paper raw (pre-normalization):", raw_print.flatten())
print("paper raw ratios R/G, B/G:", raw_print.flatten()[0]/raw_print.flatten()[1],
      raw_print.flatten()[2]/raw_print.flatten()[1])

# midgray 正規化（simple 現像 = 生曲線 + DIR なし）
from spektrafilm.model.develop import develop_simple  # noqa: E402
density_mid_simple = develop_simple(log_raw, np.asarray(film.data.log_exposure),
                                    np.asarray(film.data.density_curves))
print("midgray density (simple, raw curves):", density_mid_simple.flatten())
ds_mid = compute_density_spectral(np.asarray(film.data.channel_density),
                                  density_mid_simple,
                                  base_density=np.asarray(film.data.base_density))
light_mid = density_to_light(ds_mid, enlarger_light)
raw_mid = contract("ijk, kl->ijl", light_mid, paper_sens)
geo = np.exp(np.mean(np.log(np.fmax(raw_mid, 1e-10)), axis=2))
print("paper raw midgray:", raw_mid.flatten(), "geomean:", geo.flatten())

raw_norm = raw_print / geo
log_raw_print = np.log10(np.fmax(raw_norm, 0) + 1e-10)
print("paper log raw (normalized):", log_raw_print.flatten())

from spektrafilm.utils.morph_curves import PrintCurvesMorphParams  # noqa: E402
paper_density = develop_print_morph(log_raw_print,
                                    np.asarray(paper.data.log_exposure),
                                    paper.data.density_curves_model,
                                    PrintCurvesMorphParams(active=False),
                                    profile_type=paper.info.type)
print("paper density:", paper_density.flatten())

# スキャン
view = standard_illuminant(paper.info.viewing_illuminant)
norm = np.sum(view * STANDARD_OBSERVER_CMFS[:][:, 1])
ds_paper = compute_density_spectral(np.asarray(paper.data.channel_density),
                                    paper_density,
                                    np.asarray(paper.data.base_density))
light_scan = density_to_light(ds_paper, view)
xyz = contract("ijk,kl->ijl", light_scan, STANDARD_OBSERVER_CMFS[:]) / norm
print("XYZ:", xyz.flatten())
