// スキャン / 観察: プリント（またはリバーサルフィルム）の分光濃度を観察光源で照らし、
// CIE 1931 CMF で XYZ に積分 → グレア付加 → 表示色空間へ

import {
	D65_WHITE_XYZ,
	M_XYZ_TO_SRGB,
	adaptationMatrix,
	illuminantToXy,
	mat3ApplyVec,
	mat3Mul,
	srgbEncode,
	xyToXYZ,
	type Mat3,
} from "./colorimetry";
import { Rng, gaussianBlurChannel } from "./math";
import type { CommonData, PlanarImage, Profile } from "./types";

export interface ScanParams {
	glarePercent: number; // 表面反射グレア（%）
	glareRoughness: number;
	glareBlur: number;
	unsharpSigma: number;
	unsharpAmount: number;
}

export function scanImage(
	density: PlanarImage,
	profile: Profile, // 観察対象（印画紙 or リバーサルフィルム）
	common: CommonData,
	params: ScanParams,
	seed = 777,
): { w: number; h: number; rgba: Uint8ClampedArray } {
	const { w, h } = density;
	const nWl = common.wavelengths.length;
	const illumName = profile.info.viewing_illuminant;
	const illum = common.illuminants[illumName] ?? common.illuminants.D50;
	const cmfs = common.cmfs;

	// 正規化: Σ illum·ȳ
	let norm = 0;
	for (let l = 0; l < nWl; l++) norm += illum[l] * cmfs[l][1];

	// NaN 波長は光を通さない扱い（print.ts の dyeDensities と同じ規約）
	const chDen = new Float64Array(nWl * 3);
	const base = new Float64Array(nWl);
	for (let l = 0; l < nWl; l++) {
		let dead = false;
		for (let c = 0; c < 3; c++) {
			const v = profile.data.channel_density[l][c];
			if (v === null || Number.isNaN(v)) dead = true;
			chDen[l * 3 + c] = v === null || Number.isNaN(v) ? 0 : v;
		}
		const b = profile.data.base_density[l];
		if (b === null || Number.isNaN(b)) dead = true;
		base[l] = dead ? Number.POSITIVE_INFINITY : (b as number);
	}
	// 光源 × ベース透過 × CMF を事前積算
	const eCmf = new Float64Array(nWl * 3);
	for (let l = 0; l < nWl; l++) {
		const e = (illum[l] * Math.exp(-base[l] * Math.LN10)) / norm;
		eCmf[l * 3] = e * cmfs[l][0];
		eCmf[l * 3 + 1] = e * cmfs[l][1];
		eCmf[l * 3 + 2] = e * cmfs[l][2];
	}

	const X = new Float32Array(w * h);
	const Y = new Float32Array(w * h);
	const Z = new Float32Array(w * h);
	for (let i = 0; i < w * h; i++) {
		const c0 = density.ch[0][i];
		const c1 = density.ch[1][i];
		const c2 = density.ch[2][i];
		let x = 0;
		let y = 0;
		let z = 0;
		for (let l = 0; l < nWl; l++) {
			const d = c0 * chDen[l * 3] + c1 * chDen[l * 3 + 1] + c2 * chDen[l * 3 + 2];
			const t = Math.exp(-d * Math.LN10);
			x += t * eCmf[l * 3];
			y += t * eCmf[l * 3 + 1];
			z += t * eCmf[l * 3 + 2];
		}
		X[i] = x;
		Y[i] = y;
		Z[i] = z;
	}

	// 観察光源の XYZ（グレア成分と順応の基準）
	const illumXyzRaw: [number, number, number] = [0, 0, 0];
	for (let l = 0; l < nWl; l++) {
		illumXyzRaw[0] += illum[l] * cmfs[l][0];
		illumXyzRaw[1] += illum[l] * cmfs[l][1];
		illumXyzRaw[2] += illum[l] * cmfs[l][2];
	}
	const illumXyz: [number, number, number] = [
		illumXyzRaw[0] / norm,
		illumXyzRaw[1] / norm,
		illumXyzRaw[2] / norm,
	];

	// 表面反射グレア（対数正規のランダム場、平均 percent%）
	if (params.glarePercent > 0) {
		const rng = new Rng(seed);
		let glare = new Float32Array(w * h);
		for (let i = 0; i < w * h; i++) {
			glare[i] = rng.lognormal(
				params.glarePercent,
				params.glareRoughness * params.glarePercent,
			);
		}
		if (params.glareBlur > 0) glare = gaussianBlurChannel(glare, w, h, params.glareBlur);
		for (let i = 0; i < w * h; i++) {
			const g = glare[i] / 100;
			X[i] += g * illumXyz[0];
			Y[i] += g * illumXyz[1];
			Z[i] += g * illumXyz[2];
		}
	}

	// XYZ → sRGB（観察白色点 → D65 へ CAT02 順応）
	const whiteXy = illuminantToXy(illum, cmfs);
	const M: Mat3 = mat3Mul(
		M_XYZ_TO_SRGB,
		adaptationMatrix(xyToXYZ(whiteXy[0], whiteXy[1]), D65_WHITE_XYZ, "cat02"),
	);

	const R = new Float32Array(w * h);
	const G = new Float32Array(w * h);
	const B = new Float32Array(w * h);
	for (let i = 0; i < w * h; i++) {
		const rgb = mat3ApplyVec(M, [X[i], Y[i], Z[i]]);
		// 簡易ガマット圧縮: 無彩色軸へ射影して [0,1] に収める
		const lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
		let [r, g, b] = rgb;
		const mn = Math.min(r, g, b);
		if (mn < 0 && lum > mn) {
			const t = lum / (lum - mn);
			r = lum + (r - lum) * t;
			g = lum + (g - lum) * t;
			b = lum + (b - lum) * t;
		}
		const mx = Math.max(r, g, b);
		if (mx > 1 && mx > lum && lum < 1) {
			const t = (1 - lum) / (mx - lum);
			r = lum + (r - lum) * t;
			g = lum + (g - lum) * t;
			b = lum + (b - lum) * t;
		}
		R[i] = r;
		G[i] = g;
		B[i] = b;
	}

	// スキャナのアンシャープマスク
	let outR = R;
	let outG = G;
	let outB = B;
	if (params.unsharpSigma > 0 && params.unsharpAmount > 0) {
		const apply = (chan: Float32Array) => {
			const blurred = gaussianBlurChannel(chan, w, h, params.unsharpSigma);
			const sharp = new Float32Array(w * h);
			for (let i = 0; i < w * h; i++) {
				sharp[i] = chan[i] + params.unsharpAmount * (chan[i] - blurred[i]);
			}
			return sharp;
		};
		outR = apply(R);
		outG = apply(G);
		outB = apply(B);
	}

	const rgba = new Uint8ClampedArray(w * h * 4);
	for (let i = 0; i < w * h; i++) {
		rgba[i * 4] = srgbEncode(outR[i]) * 255;
		rgba[i * 4 + 1] = srgbEncode(outG[i]) * 255;
		rgba[i * 4 + 2] = srgbEncode(outB[i]) * 255;
		rgba[i * 4 + 3] = 255;
	}
	return { w, h, rgba };
}
