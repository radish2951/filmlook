// スペクトルアップサンプリング（hanatos 方式）
// 事前計算済みの tc 格子 → 分光 LUT に、フィルム分光感度との内積をベイクし、
// ランタイムは RGB → XYZ → xy → tri2quad → 2D LUT 参照 × 輝度 のみで露光量を得る

import {
	D65_WHITE_XYZ,
	M_SRGB_TO_XYZ,
	adaptationMatrix,
	illuminantToXy,
	mat3ApplyVec,
	mat3Mul,
	xyToXYZ,
	type Mat3,
} from "./colorimetry";
import { erf } from "./math";
import type { PlanarImage } from "./types";

export interface SpectraLut {
	n: number; // grid size (192)
	nWl: number; // 81
	data: Float32Array; // [n][n][nWl]
}

export function parseSpectraLut(buf: ArrayBuffer): SpectraLut {
	const header = new Int32Array(buf, 0, 3);
	const [n0, n1, nWl] = [header[0], header[1], header[2]];
	if (n0 !== n1) throw new Error("spectra LUT must be square");
	const data = new Float32Array(buf, 12);
	if (data.length !== n0 * n1 * nWl) throw new Error("spectra LUT size mismatch");
	return { n: n0, nWl, data };
}

// フィルムの UV/IR バンドパス窓（erf4 モデル）
function evalErf4Window(
	params: number[],
	wavelengths: number[],
): Float64Array {
	const [cUv, sUv, cIr, sIr] = params;
	const w = new Float64Array(wavelengths.length);
	for (let i = 0; i < wavelengths.length; i++) {
		const wl = wavelengths[i];
		const edgeUv = 0.5 * (1 + erf((wl - cUv) / (sUv * Math.SQRT2)));
		const edgeIr = 0.5 * (1 - erf((wl - cIr) / (sIr * Math.SQRT2)));
		w[i] = edgeUv * edgeIr;
	}
	return w;
}

// tc LUT: [n][n][3] — 各 tc 格子点の分光に (感度 × 窓) を内積したもの
export function buildTcLut(
	spectra: SpectraLut,
	logSensitivity: (number | null)[][],
	windowParams: number[] | undefined,
	illuminant: number[],
	wavelengths: number[],
): Float32Array {
	const { n, nWl, data } = spectra;
	const sens = new Float64Array(nWl * 3);
	for (let l = 0; l < nWl; l++) {
		for (let c = 0; c < 3; c++) {
			const v = logSensitivity[l][c];
			sens[l * 3 + c] = v === null || Number.isNaN(v) ? 0 : 10 ** v;
		}
	}
	// 窓を適用し、参照光源下の応答を保存するよう正規化
	if (windowParams) {
		const window = evalErf4Window(windowParams, wavelengths);
		for (let c = 0; c < 3; c++) {
			let withW = 0;
			let withoutW = 0;
			for (let l = 0; l < nWl; l++) {
				withW += sens[l * 3 + c] * illuminant[l] * window[l];
				withoutW += sens[l * 3 + c] * illuminant[l];
			}
			const norm = withW / withoutW;
			for (let l = 0; l < nWl; l++) {
				sens[l * 3 + c] *= window[l] / norm;
			}
		}
	}
	const lut = new Float32Array(n * n * 3);
	for (let i = 0; i < n * n; i++) {
		let r = 0;
		let g = 0;
		let b = 0;
		const base = i * nWl;
		for (let l = 0; l < nWl; l++) {
			const s = data[base + l];
			r += s * sens[l * 3];
			g += s * sens[l * 3 + 1];
			b += s * sens[l * 3 + 2];
		}
		lut[i * 3] = r;
		lut[i * 3 + 1] = g;
		lut[i * 3 + 2] = b;
	}
	return lut;
}

function catmullRom(p0: number, p1: number, p2: number, p3: number, t: number): number {
	return (
		p1 +
		0.5 *
			t *
			(p2 -
				p0 +
				t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)))
	);
}

// tc LUT の双三次サンプリング
export function sampleTcLut(
	lut: Float32Array,
	n: number,
	tx: number,
	ty: number,
	out: [number, number, number],
): void {
	// LUT の格子は [i][j] = [tx][ty]（メモリは i*n+j）
	const fx = Math.min(Math.max(tx, 0), 1) * (n - 1);
	const fy = Math.min(Math.max(ty, 0), 1) * (n - 1);
	const ix = Math.floor(fx);
	const iy = Math.floor(fy);
	const dx = fx - ix;
	const dy = fy - iy;
	const clamp = (v: number) => Math.min(Math.max(v, 0), n - 1);
	for (let c = 0; c < 3; c++) {
		const rows: number[] = [];
		for (let m = -1; m <= 2; m++) {
			const i = clamp(ix + m);
			const p0 = lut[(i * n + clamp(iy - 1)) * 3 + c];
			const p1 = lut[(i * n + clamp(iy)) * 3 + c];
			const p2 = lut[(i * n + clamp(iy + 1)) * 3 + c];
			const p3 = lut[(i * n + clamp(iy + 2)) * 3 + c];
			rows.push(catmullRom(p0, p1, p2, p3, dy));
		}
		out[c] = catmullRom(rows[0], rows[1], rows[2], rows[3], dx);
	}
}

// sRGB リニア画像 → 各感光層 raw 露光量
// XYZ は参照光源（D55 等）へ CAT16 で順応させた上で xy 色度と輝度に分解する
export function rgbLinearToRaw(
	img: PlanarImage,
	tcLut: Float32Array,
	lutN: number,
	referenceIlluminant: number[],
	cmfs: number[][],
): PlanarImage {
	const refXy = illuminantToXy(referenceIlluminant, cmfs);
	const refWhite = xyToXYZ(refXy[0], refXy[1]);
	const M: Mat3 = mat3Mul(
		adaptationMatrix(D65_WHITE_XYZ, refWhite, "cat16"),
		M_SRGB_TO_XYZ,
	);
	const { w, h, ch } = img;
	const out: PlanarImage = {
		w,
		h,
		ch: [new Float32Array(w * h), new Float32Array(w * h), new Float32Array(w * h)],
	};
	const raw: [number, number, number] = [0, 0, 0];
	for (let i = 0; i < w * h; i++) {
		const xyz = mat3ApplyVec(M, [ch[0][i], ch[1][i], ch[2][i]]);
		const b = xyz[0] + xyz[1] + xyz[2];
		if (b <= 1e-10) {
			out.ch[0][i] = 0;
			out.ch[1][i] = 0;
			out.ch[2][i] = 0;
			continue;
		}
		const x = xyz[0] / b;
		const y = xyz[1] / b;
		// tri2quad
		const tx = Math.min(Math.max((1 - x) * (1 - x), 0), 1);
		const ty = Math.min(Math.max(y / Math.max(1 - x, 1e-10), 0), 1);
		sampleTcLut(tcLut, lutN, tx, ty, raw);
		out.ch[0][i] = Math.max(raw[0] * b, 0);
		out.ch[1][i] = Math.max(raw[1] * b, 0);
		out.ch[2][i] = Math.max(raw[2] * b, 0);
	}
	return out;
}

// 単一 RGB 値（ミッドグレー等）の raw 露光量
export function singleRgbToRaw(
	rgb: [number, number, number],
	tcLut: Float32Array,
	lutN: number,
	referenceIlluminant: number[],
	cmfs: number[][],
): [number, number, number] {
	const img: PlanarImage = {
		w: 1,
		h: 1,
		ch: [
			Float32Array.of(rgb[0]),
			Float32Array.of(rgb[1]),
			Float32Array.of(rgb[2]),
		],
	};
	const out = rgbLinearToRaw(img, tcLut, lutN, referenceIlluminant, cmfs);
	return [out.ch[0][0], out.ch[1][0], out.ch[2][0]];
}
