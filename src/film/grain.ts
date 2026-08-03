// 粒状: Poisson–binomial 粒子モデル（密度ドメイン、CMY 層別 × fast/mid/slow サブレイヤー）
// 画素が表すフィルム実面積（µm²）から粒子数を決めるため、フォーマットと解像度に物理的に追従する

import { Rng, gaussianBlurChannel, interp1 } from "./math";
import type { PreparedCurves } from "./curves";
import type { GrainParams, PlanarImage, Profile } from "./types";

// 1 層ぶんの確率的濃度実現
function layerParticleModel(
	density: Float32Array,
	w: number,
	h: number,
	densityMax: number,
	nParticlesPerPixel: number,
	uniformity: number,
	blurParticle: number,
	rng: Rng,
): Float32Array {
	const odParticle = densityMax / nParticlesPerPixel;
	const out = new Float32Array(w * h);
	for (let i = 0; i < w * h; i++) {
		let p = density[i] / densityMax;
		p = Math.min(Math.max(p, 1e-6), 1 - 1e-6);
		const saturation = 1 - p * uniformity * (1 - 1e-6);
		const seeds = rng.poisson(nParticlesPerPixel / saturation);
		const developed = rng.binomial(seeds, p);
		out[i] = developed * odParticle * saturation;
	}
	if (blurParticle > 0) {
		return gaussianBlurChannel(out, w, h, blurParticle * Math.sqrt(odParticle));
	}
	return out;
}

// 総濃度 → サブレイヤー別濃度への分配
// x 軸: チャンネルの特性曲線（正規化済）、y 軸: サブレイヤー別曲線
function interpDensityLayers(
	densityCmy: PlanarImage,
	curves: PreparedCurves,
	profile: Profile,
	positive: boolean,
): Float32Array[][] {
	const layersData = profile.data.density_curves_layers;
	if (!layersData) throw new Error("profile has no density_curves_layers");
	const n = layersData.length;
	const { w, h } = densityCmy;
	// 曲線テーブル [ch][layer][le]
	const layerTables: Float64Array[][] = [];
	for (let c = 0; c < 3; c++) {
		const perLayer: Float64Array[] = [];
		for (let l = 0; l < 3; l++) {
			const t = new Float64Array(n);
			for (let j = 0; j < n; j++) {
				const v = layersData[j][l][c];
				t[j] = v === null || Number.isNaN(v) ? 0 : v;
			}
			perLayer.push(t);
		}
		layerTables.push(perLayer);
	}
	const result: Float32Array[][] = [];
	for (let c = 0; c < 3; c++) {
		const totalCurve = curves.normalizedTable[c];
		const xs = positive
			? Float64Array.from(totalCurve, (v) => -v)
			: totalCurve;
		const perLayer: Float32Array[] = [];
		for (let l = 0; l < 3; l++) {
			const dst = new Float32Array(w * h);
			const ys = layerTables[c][l];
			const src = densityCmy.ch[c];
			for (let i = 0; i < w * h; i++) {
				const x = positive ? -src[i] : src[i];
				dst[i] = interp1(x, xs, ys);
			}
			perLayer.push(dst);
		}
		result.push(perLayer);
	}
	return result;
}

export function applyGrain(
	densityCmy: PlanarImage,
	pixelSizeUm: number,
	params: GrainParams,
	curves: PreparedCurves,
	profile: Profile,
	positive: boolean,
	seed = 12345,
): PlanarImage {
	if (!params.active) return densityCmy;
	const { w, h } = densityCmy;
	const layersData = profile.data.density_curves_layers;
	if (!layersData) return densityCmy; // サブレイヤー情報なしのプロファイルはそのまま

	// density_max_layers[l][c] と全層合計
	const nLe = layersData.length;
	const densityMaxLayers: number[][] = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
	for (let j = 0; j < nLe; j++) {
		for (let l = 0; l < 3; l++) {
			for (let c = 0; c < 3; c++) {
				const v = layersData[j][l][c];
				if (v !== null && !Number.isNaN(v) && v > densityMaxLayers[l][c]) {
					densityMaxLayers[l][c] = v;
				}
			}
		}
	}
	const densityMaxTotal = [0, 1, 2].map(
		(c) => densityMaxLayers[0][c] + densityMaxLayers[1][c] + densityMaxLayers[2][c],
	);

	const densityLayers = interpDensityLayers(densityCmy, curves, profile, positive);

	const pixelArea = pixelSizeUm * pixelSizeUm;
	const out: PlanarImage = {
		w,
		h,
		ch: [new Float32Array(w * h), new Float32Array(w * h), new Float32Array(w * h)],
	};

	for (let c = 0; c < 3; c++) {
		const acc = out.ch[c];
		for (let l = 0; l < 3; l++) {
			const fraction = densityMaxLayers[l][c] / densityMaxTotal[c];
			const dMinLayer = fraction * params.densityMin[c];
			const dMaxLayer = densityMaxLayers[l][c] + dMinLayer;
			const particleArea =
				params.particleAreaUm2 *
				params.particleScale[c] *
				params.particleScaleLayers[l];
			const nParticles = (pixelArea * fraction) / particleArea;
			// 層濃度 + 層別 density_min
			const field = new Float32Array(w * h);
			const src = densityLayers[c][l];
			for (let i = 0; i < w * h; i++) field[i] = src[i] + dMinLayer;
			const rng = new Rng(seed + c * 101 + l * 977);
			const grain = layerParticleModel(
				field,
				w,
				h,
				dMaxLayer,
				nParticles,
				params.uniformity[c],
				params.blurDyeCloudsUm,
				rng,
			);
			for (let i = 0; i < w * h; i++) acc[i] += grain[i];
		}
	}

	// ミクロ構造クランピング（対数正規の乗算変調）
	const msBlurPx = params.microStructure[0] / pixelSizeUm;
	const msSigma = (params.microStructure[1] * 0.001) / pixelSizeUm;
	if (msSigma > 0.05) {
		const rng = new Rng(seed + 555);
		for (let c = 0; c < 3; c++) {
			let clump = new Float32Array(w * h);
			for (let i = 0; i < w * h; i++) clump[i] = rng.lognormal(1, msSigma);
			if (msBlurPx > 0.4) clump = gaussianBlurChannel(clump, w, h, msBlurPx);
			const d = out.ch[c];
			for (let i = 0; i < w * h; i++) d[i] *= clump[i];
		}
	}

	// density_min を戻し、最終ぼかし
	for (let c = 0; c < 3; c++) {
		const d = out.ch[c];
		const dm = params.densityMin[c];
		for (let i = 0; i < w * h; i++) d[i] -= dm;
		if (params.blur > 0) {
			out.ch[c] = gaussianBlurChannel(d, w, h, params.blur);
		}
	}
	return out;
}
