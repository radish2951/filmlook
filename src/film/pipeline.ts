// パイプライン統合:
// sRGB 入力 → リニア化 → 自動露出 → 分光露光 → 散乱/ハレーション →
// 特性曲線 + DIR カプラー → 粒状 → プリント露光/現像 → スキャン → sRGB 出力

import { srgbDecode } from "./colorimetry";
import { prepareCurves, developSimple, type PreparedCurves } from "./curves";
import { applyDirCouplers } from "./couplers";
import { applyGrain } from "./grain";
import { applyHalation, boostHighlights } from "./halation";
import { enlargerIlluminant, printImage } from "./print";
import { scanImage } from "./scan";
import {
	buildTcLut,
	parseSpectraLut,
	rgbLinearToRaw,
	singleRgbToRaw,
	type SpectraLut,
} from "./spectral";
import type {
	CommonData,
	PipelineParams,
	PlanarImage,
	Profile,
} from "./types";

import commonJson from "./data/common.json";
import neutralFiltersJson from "./data/neutral_print_filters.json";
import portra160 from "./data/profiles/kodak_portra_160.json";
import portra400 from "./data/profiles/kodak_portra_400.json";
import portra800 from "./data/profiles/kodak_portra_800.json";
import ektar100 from "./data/profiles/kodak_ektar_100.json";
import gold200 from "./data/profiles/kodak_gold_200.json";
import ultramax400 from "./data/profiles/kodak_ultramax_400.json";
import vision3_50d from "./data/profiles/kodak_vision3_50d.json";
import vision3_200t from "./data/profiles/kodak_vision3_200t.json";
import vision3_250d from "./data/profiles/kodak_vision3_250d.json";
import vision3_500t from "./data/profiles/kodak_vision3_500t.json";
import ektachrome100 from "./data/profiles/kodak_ektachrome_100.json";
import kodachrome64 from "./data/profiles/kodak_kodachrome_64.json";
import fujiC200 from "./data/profiles/fujifilm_c200.json";
import fujiPro400h from "./data/profiles/fujifilm_pro_400h.json";
import fujiXtra400 from "./data/profiles/fujifilm_xtra_400.json";
import fujiProvia100f from "./data/profiles/fujifilm_provia_100f.json";
import fujiVelvia100 from "./data/profiles/fujifilm_velvia_100.json";
import portraEndura from "./data/profiles/kodak_portra_endura.json";
import supraEndura from "./data/profiles/kodak_supra_endura.json";
import ultraEndura from "./data/profiles/kodak_ultra_endura.json";
import ektacolorEdge from "./data/profiles/kodak_ektacolor_edge.json";
import crystalArchive from "./data/profiles/fujifilm_crystal_archive_typeii.json";
import kodak2383 from "./data/profiles/kodak_2383.json";
import kodak2393 from "./data/profiles/kodak_2393.json";

export const FILM_PROFILES: Record<string, Profile> = {
	kodak_portra_160: portra160 as unknown as Profile,
	kodak_portra_400: portra400 as unknown as Profile,
	kodak_portra_800: portra800 as unknown as Profile,
	kodak_ektar_100: ektar100 as unknown as Profile,
	kodak_gold_200: gold200 as unknown as Profile,
	kodak_ultramax_400: ultramax400 as unknown as Profile,
	kodak_vision3_50d: vision3_50d as unknown as Profile,
	kodak_vision3_200t: vision3_200t as unknown as Profile,
	kodak_vision3_250d: vision3_250d as unknown as Profile,
	kodak_vision3_500t: vision3_500t as unknown as Profile,
	kodak_ektachrome_100: ektachrome100 as unknown as Profile,
	kodak_kodachrome_64: kodachrome64 as unknown as Profile,
	fujifilm_c200: fujiC200 as unknown as Profile,
	fujifilm_pro_400h: fujiPro400h as unknown as Profile,
	fujifilm_xtra_400: fujiXtra400 as unknown as Profile,
	fujifilm_provia_100f: fujiProvia100f as unknown as Profile,
	fujifilm_velvia_100: fujiVelvia100 as unknown as Profile,
};

export const PAPER_PROFILES: Record<string, Profile> = {
	kodak_portra_endura: portraEndura as unknown as Profile,
	kodak_supra_endura: supraEndura as unknown as Profile,
	kodak_ultra_endura: ultraEndura as unknown as Profile,
	kodak_ektacolor_edge: ektacolorEdge as unknown as Profile,
	fujifilm_crystal_archive_typeii: crystalArchive as unknown as Profile,
	kodak_2383: kodak2383 as unknown as Profile,
	kodak_2393: kodak2393 as unknown as Profile,
};

export const common = commonJson as unknown as CommonData;
const neutralFilters = neutralFiltersJson as unknown as Record<
	string,
	Record<string, Record<string, [number, number, number]>>
>;

let spectraLut: SpectraLut | null = null;

export async function initSimulator(): Promise<void> {
	if (spectraLut) return;
	const url = new URL("./data/spectra_lut.bin", import.meta.url);
	const res = await fetch(url);
	spectraLut = parseSpectraLut(await res.arrayBuffer());
}

// Node での検証用（fetch を使わずに初期化）
export function initSimulatorFromBuffer(buf: ArrayBuffer): void {
	spectraLut = parseSpectraLut(buf);
}

export function getSpectraLut(): SpectraLut {
	if (!spectraLut) throw new Error("simulator not initialized");
	return spectraLut;
}

const tcLutCache = new Map<string, Float32Array>();

export function getTcLut(stock: string, film: Profile): Float32Array {
	let lut = tcLutCache.get(stock);
	if (!lut) {
		if (!spectraLut) throw new Error("simulator not initialized");
		lut = buildTcLut(
			spectraLut,
			film.data.log_sensitivity,
			film.data.hanatos2025_adaptation_window_params,
			common.illuminants[film.info.reference_illuminant] ??
				common.illuminants.D55,
			common.wavelengths,
		);
		tcLutCache.set(stock, lut);
	}
	return lut;
}

// 中央重点測光（ミッドグレー 0.184 に合わせる EV を返す）
function measureAutoExposureEv(img: PlanarImage): number {
	const { w, h, ch } = img;
	let sum = 0;
	let weightSum = 0;
	// 長辺が [-0.5, 0.5] になる正規化（リファレンス実装と同じ）
	const sigma = 0.2;
	for (let y = 0; y < h; y++) {
		const ny = (y - h / 2) / Math.max(w, h);
		for (let x = 0; x < w; x++) {
			const nx = (x - w / 2) / Math.max(w, h);
			const wgt = Math.exp(-(nx * nx + ny * ny) / (2 * sigma * sigma));
			const i = y * w + x;
			const lum = 0.2126 * ch[0][i] + 0.7152 * ch[1][i] + 0.0722 * ch[2][i];
			sum += lum * wgt;
			weightSum += wgt;
		}
	}
	const exposure = sum / weightSum / 0.184;
	if (exposure <= 0 || !Number.isFinite(exposure)) return 0;
	return -Math.log2(exposure);
}

// フィルム固有設定（リファレンスの digest_params 相当）
// DIR 行列はタイプ別: リバーサルは現像抑制がはるかに弱い
// ハレーションは (use, antihalation) の物理プリセット
const HALATION_PRESETS: Record<
	string,
	{ sigma: [number, number, number]; strength: [number, number, number] }
> = {
	"still/strong": { sigma: [65, 65, 65], strength: [0.015, 0.005, 0] },
	"still/weak": { sigma: [65, 65, 65], strength: [0.08, 0.02, 0] },
	"still/no": { sigma: [65, 65, 65], strength: [0.3, 0.1, 0.015] },
	"cine/strong": { sigma: [50, 50, 50], strength: [0.015, 0.005, 0] },
	"cine/weak": { sigma: [50, 50, 50], strength: [0.08, 0.02, 0] },
	"cine/no": { sigma: [50, 50, 50], strength: [0.3, 0.1, 0.015] },
};

export function applyFilmSpecifics(
	params: PipelineParams,
	film: Profile,
): PipelineParams {
	const positive = film.info.type === "positive";
	const dirCouplers = {
		...params.dirCouplers,
		...(positive
			? {
					matrixSelf: [0.12, 0.08, 0.06] as [number, number, number],
					matrixInter: [
						[0.12, 0.06],
						[0.08, 0.06],
						[0.06, 0.06],
					] as PipelineParams["dirCouplers"]["matrixInter"],
				}
			: {
					matrixSelf: [0.336, 0.319, 0.273] as [number, number, number],
					matrixInter: [
						[0.353, 0.302],
						[0.154, 0.353],
						[0.168, 0.226],
					] as PipelineParams["dirCouplers"]["matrixInter"],
				}),
	};
	// ストック固有の DIR 調整（リファレンス実装と同じ実測合わせ込み値）
	if (film.info.stock === "fujifilm_velvia_100") {
		dirCouplers.matrixSelf = [0.108, 0.072, 0.054];
		dirCouplers.matrixInter = [
			[0.108, 0.054],
			[0.072, 0.054],
			[0.054, 0.054],
		];
	} else if (film.info.stock === "fujifilm_provia_100f") {
		dirCouplers.matrixSelf = [0.156, 0.104, 0.078];
		dirCouplers.matrixInter = [
			[0.156, 0.078],
			[0.104, 0.078],
			[0.078, 0.078],
		];
	}
	const info = film.info as unknown as { use?: string; antihalation?: string };
	const preset = HALATION_PRESETS[`${info.use}/${info.antihalation}`];
	const halation = preset
		? {
				...params.halation,
				halationFirstSigmaUm: preset.sigma,
				halationStrength: preset.strength,
			}
		: params.halation;
	return { ...params, dirCouplers, halation };
}

export function neutralCcValues(
	paperStock: string,
	filmStock: string,
): [number, number, number] {
	const byIllum = neutralFilters[paperStock];
	const cc = byIllum?.["TH-KG3"]?.[filmStock];
	if (cc) return [cc[0], cc[1], cc[2]];
	return [0, 65, 55]; // Kodak CC の一般的な中性値
}

// プリント露光正規化の基準になるミッドグレーの CMY 濃度（DIR・粒状なし、EV 補正込み）
export function midgrayCmyDensity(
	params: PipelineParams,
	film: Profile,
	curves: PreparedCurves,
): [number, number, number] {
	const lut = getSpectraLut();
	const refIlluminant =
		common.illuminants[film.info.reference_illuminant] ?? common.illuminants.D55;
	const midRaw = singleRgbToRaw(
		[0.184, 0.184, 0.184],
		getTcLut(params.filmStock, film),
		lut.n,
		refIlluminant,
		common.cmfs,
	);
	const evComp = 2 ** params.exposureEv;
	const midLog: PlanarImage = {
		w: 1,
		h: 1,
		ch: [
			Float32Array.of(Math.log10(midRaw[0] * evComp + 1e-10)),
			Float32Array.of(Math.log10(midRaw[1] * evComp + 1e-10)),
			Float32Array.of(Math.log10(midRaw[2] * evComp + 1e-10)),
		],
	};
	const midDensity = developSimple(midLog, curves.raw);
	return [midDensity.ch[0][0], midDensity.ch[1][0], midDensity.ch[2][0]];
}

export function processImage(
	rgba: Uint8ClampedArray,
	w: number,
	h: number,
	rawParams: PipelineParams,
): { w: number; h: number; rgba: Uint8ClampedArray } {
	const film = FILM_PROFILES[rawParams.filmStock];
	const paper = PAPER_PROFILES[rawParams.paperStock];
	if (!film) throw new Error(`unknown film stock: ${rawParams.filmStock}`);
	if (!spectraLut) throw new Error("simulator not initialized");
	const params = applyFilmSpecifics(rawParams, film);

	// 1. sRGB → リニア
	const linear: PlanarImage = {
		w,
		h,
		ch: [new Float32Array(w * h), new Float32Array(w * h), new Float32Array(w * h)],
	};
	const decodeLut = new Float32Array(256);
	for (let i = 0; i < 256; i++) decodeLut[i] = srgbDecode(i / 255);
	for (let i = 0; i < w * h; i++) {
		linear.ch[0][i] = decodeLut[rgba[i * 4]];
		linear.ch[1][i] = decodeLut[rgba[i * 4 + 1]];
		linear.ch[2][i] = decodeLut[rgba[i * 4 + 2]];
	}

	// 2. 自動露出 + 露出補正
	const autoEv = params.autoExposure ? measureAutoExposureEv(linear) : 0;
	const exposureScale = 2 ** (autoEv + params.exposureEv);

	// 3. 分光露光（各感光層の raw 露光量）
	const tcLut = getTcLut(params.filmStock, film);
	const refIlluminant =
		common.illuminants[film.info.reference_illuminant] ?? common.illuminants.D55;
	const raw = rgbLinearToRaw(linear, tcLut, spectraLut.n, refIlluminant, common.cmfs);
	for (let c = 0; c < 3; c++) {
		const d = raw.ch[c];
		for (let i = 0; i < w * h; i++) d[i] *= exposureScale;
	}

	// 4. 光学効果（µm 単位、フォーマット依存）
	const pixelSizeUm = (params.filmFormatMm * 1000) / Math.max(w, h);
	boostHighlights(
		raw,
		params.halation.boostEv,
		params.halation.boostRange,
		params.halation.protectEv,
	);
	const rawHalated = applyHalation(raw, params.halation, pixelSizeUm);

	// 5. log 露光量 → 現像（特性曲線 + DIR カプラー + 粒状）
	const logRaw: PlanarImage = {
		w,
		h,
		ch: [new Float32Array(w * h), new Float32Array(w * h), new Float32Array(w * h)],
	};
	for (let c = 0; c < 3; c++) {
		const src = rawHalated.ch[c];
		const dst = logRaw.ch[c];
		for (let i = 0; i < w * h; i++) {
			dst[i] = Math.log10(Math.max(src[i], 0) + 1e-10);
		}
	}
	const curves = prepareCurves(film);
	const positive = film.info.type === "positive";
	let density = developSimple(logRaw, curves.normalized);
	density = applyDirCouplers(
		density,
		logRaw,
		pixelSizeUm,
		curves,
		params.dirCouplers,
		positive,
	);
	density = applyGrain(
		density,
		pixelSizeUm,
		params.grain,
		curves,
		film,
		positive,
	);

	// 6. リバーサルはそのままスキャン、ネガはプリントしてからスキャン
	if (positive) {
		return scanImage(density, film, common, {
			glarePercent: 0,
			glareRoughness: 0.7,
			glareBlur: 0.5,
			unsharpSigma: params.scannerUnsharp[0],
			unsharpAmount: params.scannerUnsharp[1],
		});
	}

	if (!paper) throw new Error(`unknown paper stock: ${params.paperStock}`);

	const midgrayCmy = midgrayCmyDensity(params, film, curves);

	const cc = neutralCcValues(params.paperStock, params.filmStock);
	const printIlluminant = enlargerIlluminant(
		common.illuminants["TH-KG3"],
		common.dichroic_filters_cmy,
		[cc[0], cc[1] + params.mFilterShift, cc[2] + params.yFilterShift],
	);

	const paperDensity = printImage(
		{
			film,
			paper,
			common,
			printIlluminant,
			midgrayCmy,
			printExposure: params.printExposure,
		},
		density,
	);

	return scanImage(paperDensity, paper, common, {
		glarePercent: params.glarePercent,
		glareRoughness: 0.7,
		glareBlur: 0.5,
		unsharpSigma: params.scannerUnsharp[0],
		unsharpAmount: params.scannerUnsharp[1],
	});
}
