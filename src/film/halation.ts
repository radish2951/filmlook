// 乳剤内散乱とハレーション（露光の線形域で適用）
// 散乱: エネルギー保存の Gaussian コア + 指数テール混合（実測フィルム MTF 準拠）
// ハレーション: ベース背面反射の多重バウンス和。層順（青感が上、赤感が下）により赤が最強

import { exponentialBlurChannel, gaussianBlurChannel } from "./math";
import type { HalationParams, PlanarImage } from "./types";

// clip 前の照度を復元するハイライトブースト（SDR 入力のクリップ域を持ち上げる）
export function boostHighlights(
	img: PlanarImage,
	boostEv: number,
	boostRange: number,
	protectEv: number,
	midgray = 0.184,
): void {
	if (boostEv <= 0) return;
	let maxRaw = 0;
	for (let c = 0; c < 3; c++) {
		const d = img.ch[c];
		for (let i = 0; i < d.length; i++) if (d[i] > maxRaw) maxRaw = d[i];
	}
	if (maxRaw <= 0) return;
	const rawX0 = Math.min(Math.max(midgray * 2 ** protectEv, 0), maxRaw);
	if (rawX0 === maxRaw) return;
	const a = 28 ** (1 - boostRange);
	const x0 = rawX0 / maxRaw;
	const denom = Math.exp(a * (1 - x0)) - a * (1 - x0) - 1;
	if (denom <= 0) return;
	const k = (2 ** boostEv - 1) / denom;
	const boostScale = k * maxRaw;
	const invMaxRaw = 1 / maxRaw;
	for (let c = 0; c < 3; c++) {
		const d = img.ch[c];
		for (let i = 0; i < d.length; i++) {
			const x = d[i];
			if (x > rawX0) {
				const dx = (x - rawX0) * invMaxRaw;
				d[i] = x + boostScale * (Math.exp(a * dx) - a * dx - 1);
			}
		}
	}
}

export function applyHalation(
	raw: PlanarImage,
	p: HalationParams,
	pixelSizeUm: number,
): PlanarImage {
	if (!p.active) return raw;
	const { w, h } = raw;
	let current = raw;

	// 1. 乳剤内散乱
	if (p.scatterAmount > 0) {
		const out: PlanarImage = { w, h, ch: [null!, null!, null!] };
		for (let c = 0; c < 3; c++) {
			const sigmaPx = (p.scatterCoreUm[c] * p.scatterSpatialScale) / pixelSizeUm;
			const tailPx = (p.scatterTailUm[c] * p.scatterSpatialScale) / pixelSizeUm;
			const wS = p.scatterTailWeight[c];
			const src = current.ch[c];
			const core = gaussianBlurChannel(src, w, h, Math.max(sigmaPx, 1e-6));
			const tail = exponentialBlurChannel(src, w, h, Math.max(tailPx, 1e-6));
			const dst = new Float32Array(w * h);
			const s = p.scatterAmount;
			for (let i = 0; i < w * h; i++) {
				const scattered = (1 - wS) * core[i] + wS * tail[i];
				dst[i] = (1 - s) * src[i] + s * scattered;
			}
			out.ch[c] = dst;
		}
		current = out;
	}

	// 2. 背面反射ハレーション（多重バウンス、σ√k 間隔）
	const N = p.halationNBounces;
	if (N >= 1 && p.halationAmount > 0) {
		const rho = p.halationBounceDecay;
		const decay: number[] = [];
		let decaySum = 0;
		for (let k = 1; k <= N; k++) {
			const v = rho ** (k - 1);
			decay.push(v);
			decaySum += v;
		}
		const out: PlanarImage = { w, h, ch: [null!, null!, null!] };
		for (let c = 0; c < 3; c++) {
			const aTot = p.halationStrength[c] * p.halationAmount;
			const src = current.ch[c];
			if (aTot <= 0) {
				out.ch[c] = src.slice();
				continue;
			}
			const sigmaBase =
				(p.halationFirstSigmaUm[c] * p.halationSpatialScale) / pixelSizeUm;
			const blurSum = new Float32Array(w * h);
			for (let k = 1; k <= N; k++) {
				const wk = decay[k - 1] / decaySum;
				const blurred = gaussianBlurChannel(
					src,
					w,
					h,
					Math.max(sigmaBase * Math.sqrt(k), 1e-6),
				);
				for (let i = 0; i < w * h; i++) blurSum[i] += wk * blurred[i];
			}
			const dst = new Float32Array(w * h);
			const norm = p.halationRenormalize ? 1 / (1 + aTot) : 1;
			for (let i = 0; i < w * h; i++) {
				dst[i] = (src[i] + aTot * blurSum[i]) * norm;
			}
			out.ch[c] = dst;
		}
		current = out;
	}
	return current;
}
