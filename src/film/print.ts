// プリント露光: ネガの分光濃度（色素 + オレンジマスク）を Beer–Lambert で透過し、
// ダイクロイック Y/M フィルター付き引き伸ばし光源で印画紙を露光する

import { developWithCdfModel } from "./curves";
import type { CommonData, PlanarImage, Profile } from "./types";

// CC 値（Kodak, 100 = 濃度 1.0）でダイクロイックフィルターを適用した光源
export function enlargerIlluminant(
	lightSource: number[],
	dichroicsCmy: number[][],
	ccValues: [number, number, number], // C, M, Y
): Float64Array {
	const n = lightSource.length;
	const out = new Float64Array(n);
	const t = ccValues.map((v) => 10 ** (-v / 100));
	for (let i = 0; i < n; i++) {
		let total = 1;
		for (let f = 0; f < 3; f++) {
			total *= 1 - (1 - dichroicsCmy[i][f]) * (1 - t[f]);
		}
		out[i] = lightSource[i] * total;
	}
	return out;
}

function sensitivityLinear(profile: Profile): Float64Array {
	const ls = profile.data.log_sensitivity;
	const out = new Float64Array(ls.length * 3);
	for (let l = 0; l < ls.length; l++) {
		for (let c = 0; c < 3; c++) {
			const v = ls[l][c];
			out[l * 3 + c] = v === null || Number.isNaN(v) ? 0 : 10 ** v;
		}
	}
	return out;
}

// NaN の波長は「データ範囲外 = 光を通さない」扱い（リファレンス実装と同じ）
// base を +Infinity にすると Beer–Lambert で透過が 0 になる
export function dyeDensities(profile: Profile): { chDen: Float64Array; base: Float64Array } {
	const cd = profile.data.channel_density;
	const bd = profile.data.base_density;
	const n = cd.length;
	const chDen = new Float64Array(n * 3);
	const base = new Float64Array(n);
	for (let l = 0; l < n; l++) {
		let dead = false;
		for (let c = 0; c < 3; c++) {
			const v = cd[l][c];
			if (v === null || Number.isNaN(v)) dead = true;
			chDen[l * 3 + c] = v === null || Number.isNaN(v) ? 0 : v;
		}
		const b = bd[l];
		if (b === null || Number.isNaN(b)) dead = true;
		base[l] = dead ? Number.POSITIVE_INFINITY : (b as number);
	}
	return { chDen, base };
}

// 単一 CMY 濃度 → 印画紙 raw（分光積分）
function cmyToPaperRaw(
	cmy: [number, number, number],
	filmDye: { chDen: Float64Array; base: Float64Array },
	printIlluminant: Float64Array,
	paperSens: Float64Array,
	nWl: number,
): [number, number, number] {
	let r = 0;
	let g = 0;
	let b = 0;
	for (let l = 0; l < nWl; l++) {
		const d =
			cmy[0] * filmDye.chDen[l * 3] +
			cmy[1] * filmDye.chDen[l * 3 + 1] +
			cmy[2] * filmDye.chDen[l * 3 + 2] +
			filmDye.base[l];
		const light = printIlluminant[l] * Math.exp(-d * Math.LN10);
		r += light * paperSens[l * 3];
		g += light * paperSens[l * 3 + 1];
		b += light * paperSens[l * 3 + 2];
	}
	return [r, g, b];
}

export interface PrintSetup {
	film: Profile;
	paper: Profile;
	common: CommonData;
	printIlluminant: Float64Array;
	// ミッドグレーネガの CMY 濃度（DIR・粒状なしの単純現像で算出）
	midgrayCmy: [number, number, number];
	printExposure: number;
}

// ネガ CMY 濃度画像 → 印画紙 log raw → 印画紙 CMY 濃度
export function printImage(setup: PrintSetup, filmDensity: PlanarImage): PlanarImage {
	const { w, h } = filmDensity;
	const nWl = setup.common.wavelengths.length;
	const filmDye = dyeDensities(setup.film);
	const paperSens = sensitivityLinear(setup.paper);

	// ミッドグレー正規化（幾何平均で露光係数を決める＝プリンターの自動露光）
	const rawMid = cmyToPaperRaw(
		setup.midgrayCmy,
		filmDye,
		setup.printIlluminant,
		paperSens,
		nWl,
	);
	const geomean = Math.exp(
		(Math.log(Math.max(rawMid[0], 1e-10)) +
			Math.log(Math.max(rawMid[1], 1e-10)) +
			Math.log(Math.max(rawMid[2], 1e-10))) /
			3,
	);
	const factor = setup.printExposure / geomean;

	const logRaw: PlanarImage = {
		w,
		h,
		ch: [new Float32Array(w * h), new Float32Array(w * h), new Float32Array(w * h)],
	};
	const cmy: [number, number, number] = [0, 0, 0];
	for (let i = 0; i < w * h; i++) {
		cmy[0] = filmDensity.ch[0][i];
		cmy[1] = filmDensity.ch[1][i];
		cmy[2] = filmDensity.ch[2][i];
		const raw = cmyToPaperRaw(cmy, filmDye, setup.printIlluminant, paperSens, nWl);
		logRaw.ch[0][i] = Math.log10(Math.max(raw[0] * factor, 0) + 1e-10);
		logRaw.ch[1][i] = Math.log10(Math.max(raw[1] * factor, 0) + 1e-10);
		logRaw.ch[2][i] = Math.log10(Math.max(raw[2] * factor, 0) + 1e-10);
	}

	const model = setup.paper.data.density_curves_model;
	if (!model) throw new Error("paper profile has no density_curves_model");
	return developWithCdfModel(logRaw, model, setup.paper.info.type);
}
