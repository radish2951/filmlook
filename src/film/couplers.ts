// DIR カプラー（層間効果）
// 現像で生成した濃度に比例して抑制剤が放出され、空間拡散ののち
// 自層（ローカルコントラスト低下・エッジ効果）と他層（彩度向上）の露光を実効的に減じる

import { UniformInterp, exponentialBlurChannel, gaussianBlurChannel, interp1 } from "./math";
import type { PreparedCurves } from "./curves";
import type { DirCouplersParams, PlanarImage } from "./types";

// 3×3 抑制行列（行 = 放出層 donor、列 = 受容層 receiver）
export function dirCouplersMatrix(p: DirCouplersParams): number[] {
	const m = [
		p.matrixSelf[0], p.matrixInter[0][0], p.matrixInter[0][1],
		p.matrixInter[1][0], p.matrixSelf[1], p.matrixInter[1][1],
		p.matrixInter[2][0], p.matrixInter[2][1], p.matrixSelf[2],
	];
	return m.map((v) => v * p.amount);
}

// データシートの特性曲線は DIR 込みの実測値なので、
// グレーランプが再現されるよう「カプラー適用前」の曲線を逆算する
export function curvesBeforeDirCouplers(
	curves: PreparedCurves,
	matrix: number[],
	positive: boolean,
): [UniformInterp, UniformInterp, UniformInterp] {
	const le = curves.logExposure;
	const n = le.length;
	const corrected: Float64Array[] = [];
	for (let i = 0; i < 3; i++) {
		// couplers_amount(le) = Σ_k D_silver_k(le) · M[k][i]
		const amount = new Float64Array(n);
		for (let j = 0; j < n; j++) {
			let a = 0;
			for (let k = 0; k < 3; k++) {
				const d = curves.normalizedTable[k][j];
				const silver = positive ? curves.dMax[k] - d : d;
				a += silver * matrix[k * 3 + i];
			}
			amount[j] = a;
		}
		// le0 = le - amount, corrected(le) = interp(le, le0, D(le))
		const le0 = new Float64Array(n);
		for (let j = 0; j < n; j++) le0[j] = le[j] - amount[j];
		const out = new Float64Array(n);
		const dc = curves.normalizedTable[i];
		if (positive) {
			const negDc = Float64Array.from(dc, (v) => -v);
			for (let j = 0; j < n; j++) out[j] = -interp1(le[j], le0, negDc);
		} else {
			for (let j = 0; j < n; j++) out[j] = interp1(le[j], le0, dc);
		}
		corrected.push(out);
	}
	return [
		new UniformInterp(le, corrected[0]),
		new UniformInterp(le, corrected[1]),
		new UniformInterp(le, corrected[2]),
	];
}

// 1-pass 補正: logRaw′ = logRaw − K∗(D_silver·M) → 補正前曲線で再現像
export function applyDirCouplers(
	densityCmy: PlanarImage,
	logRaw: PlanarImage,
	pixelSizeUm: number,
	curves: PreparedCurves,
	params: DirCouplersParams,
	positive: boolean,
): PlanarImage {
	if (!params.active) return densityCmy;
	const { w, h } = densityCmy;
	const matrix = dirCouplersMatrix(params);
	const curves0 = curvesBeforeDirCouplers(curves, matrix, positive);

	// 抑制剤量 = D_silver · M（チャンネル毎）
	const correction: Float32Array[] = [
		new Float32Array(w * h),
		new Float32Array(w * h),
		new Float32Array(w * h),
	];
	const shift = params.highExposureShift;
	for (let i = 0; i < w * h; i++) {
		const silver: [number, number, number] = [0, 0, 0];
		for (let k = 0; k < 3; k++) {
			let d = densityCmy.ch[k][i];
			if (positive) d = curves.dMax[k] - d;
			if (shift > 0) d += shift * d * d;
			silver[k] = d;
		}
		for (let m = 0; m < 3; m++) {
			correction[m][i] =
				silver[0] * matrix[m] +
				silver[1] * matrix[3 + m] +
				silver[2] * matrix[6 + m];
		}
	}

	// 空間拡散: Gaussian コア + 指数テール
	if (params.diffusionSizeUm > 0 && pixelSizeUm > 0) {
		const sigmaPx = params.diffusionSizeUm / pixelSizeUm;
		const tailPx = params.diffusionTailUm / pixelSizeUm;
		const tw = params.diffusionTailWeight;
		for (let c = 0; c < 3; c++) {
			const core = gaussianBlurChannel(correction[c], w, h, sigmaPx);
			const tail = exponentialBlurChannel(correction[c], w, h, tailPx);
			const dst = correction[c];
			for (let i = 0; i < w * h; i++) {
				dst[i] = (1 - tw) * core[i] + tw * tail[i];
			}
		}
	}

	// 補正後 log 露光量で「カプラー前曲線」から濃度を再補間
	const out: PlanarImage = {
		w,
		h,
		ch: [new Float32Array(w * h), new Float32Array(w * h), new Float32Array(w * h)],
	};
	for (let c = 0; c < 3; c++) {
		const src = logRaw.ch[c];
		const corr = correction[c];
		const dst = out.ch[c];
		const curve = curves0[c];
		for (let i = 0; i < w * h; i++) dst[i] = curve.at(src[i] - corr[i]);
	}
	return out;
}
