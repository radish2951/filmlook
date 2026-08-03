// 出力ガマット圧縮: Oklab の LCh でクロマをソフトニー圧縮し、
// 明度は上側のみロールオフして [0,1]³ に滑らかに収める
// （リファレンス実装の CAM16-UCS 圧縮に相当する簡潔な知覚的近似）
// ニーはガマット境界の内側 knee·cMax から始まるため、境界で不連続にならない

// Björn Ottosson の Oklab（linear sRGB 直結の行列）
function linearSrgbToOklab(
	r: number,
	g: number,
	b: number,
): [number, number, number] {
	const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
	const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
	const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
	return [
		0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
		1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
		0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
	];
}

function oklabToLinearSrgb(
	L: number,
	a: number,
	bb: number,
): [number, number, number] {
	const l = (L + 0.3963377774 * a + 0.2158037573 * bb) ** 3;
	const m = (L - 0.1055613458 * a - 0.0638541728 * bb) ** 3;
	const s = (L - 0.0894841775 * a - 1.291485548 * bb) ** 3;
	return [
		4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
		-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
		-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s,
	];
}

function inGamut(r: number, g: number, b: number, eps = 1e-4): boolean {
	return (
		r >= -eps && r <= 1 + eps && g >= -eps && g <= 1 + eps && b >= -eps && b <= 1 + eps
	);
}

// 与えた (L, h) で sRGB に収まる最大クロマを二分探索
function maxChroma(L: number, cosH: number, sinH: number, cUpper: number): number {
	let lo = 0;
	let hi = cUpper;
	for (let i = 0; i < 16; i++) {
		const mid = (lo + hi) / 2;
		const [r, g, b] = oklabToLinearSrgb(L, mid * cosH, mid * sinH);
		if (inGamut(r, g, b)) lo = mid;
		else hi = mid;
	}
	return lo;
}

// 上側のみのソフトロールオフ（threshold 以下は恒等、無限大 → 1 に漸近）
function rolloffHigh(v: number, threshold: number): number {
	if (v <= threshold) return v;
	const range = 1 - threshold;
	return threshold + range * (1 - Math.exp(-(v - threshold) / range));
}

// ニー付きクロマ圧縮: knee·cMax までは恒等、それ以上は cMax に漸近
function compressChroma(c: number, cMax: number, knee: number): number {
	const c0 = knee * cMax;
	if (c <= c0) return c;
	const range = cMax - c0;
	if (range <= 1e-9) return c0;
	return c0 + range * (1 - Math.exp(-(c - c0) / range));
}

export function compressToGamut(
	R: Float32Array,
	G: Float32Array,
	B: Float32Array,
	len: number,
	lightnessThreshold = 0.97,
	chromaKnee = 0.8,
): void {
	for (let i = 0; i < len; i++) {
		const r = R[i];
		const g = G[i];
		const b = B[i];
		const [L0, a, ob] = linearSrgbToOklab(r, g, b);
		const L = rolloffHigh(L0, lightnessThreshold);
		if (!Number.isFinite(L) || L <= 0) {
			R[i] = 0;
			G[i] = 0;
			B[i] = 0;
			continue;
		}
		const c = Math.hypot(a, ob);
		if (c < 1e-6) {
			const [rr, gg, bb] = oklabToLinearSrgb(L, 0, 0);
			R[i] = Math.min(Math.max(rr, 0), 1);
			G[i] = Math.min(Math.max(gg, 0), 1);
			B[i] = Math.min(Math.max(bb, 0), 1);
			continue;
		}
		// 高速スキップ: 明度未変更かつ、クロマを 1/knee 倍してもガマット内
		// → c < knee·cMax が保証されるので恒等
		if (L === L0 && inGamut(r, g, b, 0)) {
			const [r2, g2, b2] = oklabToLinearSrgb(L, a / chromaKnee, ob / chromaKnee);
			if (inGamut(r2, g2, b2)) continue;
		}
		const cosH = a / c;
		const sinH = ob / c;
		const cMax = maxChroma(L, cosH, sinH, Math.max(c, 0.4));
		const cNew = compressChroma(c, cMax, chromaKnee);
		const [rr, gg, bb] = oklabToLinearSrgb(L, cosH * cNew, sinH * cNew);
		R[i] = Math.min(Math.max(rr, 0), 1);
		G[i] = Math.min(Math.max(gg, 0), 1);
		B[i] = Math.min(Math.max(bb, 0), 1);
	}
}
