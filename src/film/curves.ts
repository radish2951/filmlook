// 特性曲線: log 露光量 → 濃度の補間、および Gaussian CDF 和によるパラメトリック評価

import { UniformInterp, normCdf } from "./math";
import type { DensityCurvesModel, PlanarImage, Profile } from "./types";

export interface PreparedCurves {
	logExposure: number[];
	// NaN 除去済みの各チャンネル曲線（生値）
	raw: [UniformInterp, UniformInterp, UniformInterp];
	// min 差し引き済み（現像パイプラインで使用）
	normalized: [UniformInterp, UniformInterp, UniformInterp];
	normalizedTable: Float64Array[]; // [3][256] couplers の曲線逆算に使用
	dMin: [number, number, number];
	dMax: [number, number, number]; // normalized の最大値
}

// NaN を線形補間で埋める（端は最近傍値）
function fillNan(values: (number | null)[]): Float64Array {
	const n = values.length;
	const out = new Float64Array(n);
	let lastValid = -1;
	for (let i = 0; i < n; i++) {
		const v = values[i];
		if (v !== null && !Number.isNaN(v)) {
			if (lastValid < 0) {
				for (let j = 0; j <= i; j++) out[j] = v;
			} else if (lastValid < i - 1) {
				for (let j = lastValid + 1; j < i; j++) {
					const t = (j - lastValid) / (i - lastValid);
					out[j] = out[lastValid] * (1 - t) + v * t;
				}
			}
			out[i] = v;
			lastValid = i;
		}
	}
	if (lastValid < 0) throw new Error("density curve is all NaN");
	for (let j = lastValid + 1; j < n; j++) out[j] = out[lastValid];
	return out;
}

export function prepareCurves(profile: Profile): PreparedCurves {
	const le = profile.data.log_exposure;
	const n = le.length;
	const rawTables: Float64Array[] = [];
	const normTables: Float64Array[] = [];
	const dMin: [number, number, number] = [0, 0, 0];
	const dMax: [number, number, number] = [0, 0, 0];
	for (let c = 0; c < 3; c++) {
		const col = profile.data.density_curves.map((row) => row[c]);
		const filled = fillNan(col);
		rawTables.push(filled);
		let mn = Number.POSITIVE_INFINITY;
		let mx = Number.NEGATIVE_INFINITY;
		for (let i = 0; i < n; i++) {
			mn = Math.min(mn, filled[i]);
			mx = Math.max(mx, filled[i]);
		}
		const norm = new Float64Array(n);
		for (let i = 0; i < n; i++) norm[i] = filled[i] - mn;
		normTables.push(norm);
		dMin[c] = mn;
		dMax[c] = mx - mn;
	}
	return {
		logExposure: le,
		raw: [
			new UniformInterp(le, rawTables[0]),
			new UniformInterp(le, rawTables[1]),
			new UniformInterp(le, rawTables[2]),
		],
		normalized: [
			new UniformInterp(le, normTables[0]),
			new UniformInterp(le, normTables[1]),
			new UniformInterp(le, normTables[2]),
		],
		normalizedTable: normTables,
		dMin,
		dMax,
	};
}

// log raw 画像 → CMY 濃度画像
export function developSimple(
	logRaw: PlanarImage,
	curves: [UniformInterp, UniformInterp, UniformInterp],
): PlanarImage {
	const { w, h } = logRaw;
	const out: PlanarImage = {
		w,
		h,
		ch: [new Float32Array(w * h), new Float32Array(w * h), new Float32Array(w * h)],
	};
	for (let c = 0; c < 3; c++) {
		const src = logRaw.ch[c];
		const dst = out.ch[c];
		const curve = curves[c];
		for (let i = 0; i < w * h; i++) dst[i] = curve.at(src[i]);
	}
	return out;
}

// Gaussian CDF 和のパラメトリック曲線（プリント現像に使用）
// positive のとき z の符号を反転（露光で濃度が下がる）
export function evalCdfModel(
	logE: number,
	model: DensityCurvesModel,
	channel: number,
	profileType: "negative" | "positive",
): number {
	const centers = model.centers[channel];
	const amps = model.amplitudes[channel];
	const sigmas = model.sigmas[channel];
	let total = 0;
	for (let l = 0; l < centers.length; l++) {
		let z = (logE - centers[l]) / sigmas[l];
		if (profileType === "positive") z = -z;
		total += amps[l] * normCdf(z);
	}
	return total;
}

export function developWithCdfModel(
	logRaw: PlanarImage,
	model: DensityCurvesModel,
	profileType: "negative" | "positive",
): PlanarImage {
	const { w, h } = logRaw;
	// 高速化: logE の全域をテーブル化してから補間
	const N = 1024;
	const lo = -6;
	const hi = 6;
	const out: PlanarImage = {
		w,
		h,
		ch: [new Float32Array(w * h), new Float32Array(w * h), new Float32Array(w * h)],
	};
	for (let c = 0; c < 3; c++) {
		const xs = new Float64Array(N);
		const ys = new Float64Array(N);
		for (let i = 0; i < N; i++) {
			xs[i] = lo + ((hi - lo) * i) / (N - 1);
			ys[i] = evalCdfModel(xs[i], model, c, profileType);
		}
		const interp = new UniformInterp(xs, ys);
		const src = logRaw.ch[c];
		const dst = out.ch[c];
		for (let i = 0; i < w * h; i++) dst[i] = interp.at(src[i]);
	}
	return out;
}
