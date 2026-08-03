// 数値計算基盤: 補間、erf、分離型 2D フィルタ、乱数

export function erf(x: number): number {
	// Abramowitz & Stegun 7.1.26 (max abs error 1.5e-7)
	const sign = x < 0 ? -1 : 1;
	const ax = Math.abs(x);
	const t = 1 / (1 + 0.3275911 * ax);
	const y =
		1 -
		(((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t -
			0.284496736) *
			t +
			0.254829592) *
			t *
			Math.exp(-ax * ax);
	return sign * y;
}

export function normCdf(z: number): number {
	return 0.5 * (1 + erf(z / Math.SQRT2));
}

// np.interp 相当: xs 昇順、範囲外は端値クランプ
export function interp1(x: number, xs: ArrayLike<number>, ys: ArrayLike<number>): number {
	const n = xs.length;
	if (x <= xs[0]) return ys[0];
	if (x >= xs[n - 1]) return ys[n - 1];
	// binary search: largest i with xs[i] <= x
	let lo = 0;
	let hi = n - 1;
	while (hi - lo > 1) {
		const mid = (lo + hi) >> 1;
		if (xs[mid] <= x) lo = mid;
		else hi = mid;
	}
	const t = (x - xs[lo]) / (xs[lo + 1] - xs[lo]);
	return ys[lo] + t * (ys[lo + 1] - ys[lo]);
}

// 等間隔グリッド用の高速版（グリッド前提: x0 + i*dx）
export class UniformInterp {
	private x0: number;
	private inv_dx: number;
	readonly ys: Float64Array;
	constructor(xs: ArrayLike<number>, ys: ArrayLike<number>) {
		this.x0 = xs[0];
		this.inv_dx = (xs.length - 1) / (xs[xs.length - 1] - xs[0]);
		this.ys = Float64Array.from(ys as number[]);
	}
	at(x: number): number {
		const ys = this.ys;
		const n = ys.length;
		const f = (x - this.x0) * this.inv_dx;
		if (f <= 0) return ys[0];
		if (f >= n - 1) return ys[n - 1];
		const i = Math.floor(f);
		const t = f - i;
		return ys[i] + t * (ys[i + 1] - ys[i]);
	}
}

// ---------------------------------------------------------------------------
// 分離型 Gaussian blur（scipy mode='reflect' 相当の境界処理）
// ---------------------------------------------------------------------------

function gaussianKernel(sigma: number, truncate = 3.0): Float64Array {
	const radius = Math.max(1, Math.round(truncate * sigma));
	const k = new Float64Array(2 * radius + 1);
	let total = 0;
	for (let i = -radius; i <= radius; i++) {
		const v = Math.exp(-0.5 * (i / sigma) * (i / sigma));
		k[i + radius] = v;
		total += v;
	}
	for (let i = 0; i < k.length; i++) k[i] /= total;
	return k;
}

function reflect(i: number, n: number): number {
	// (d c b a | a b c d | d c b a)
	if (i >= 0 && i < n) return i;
	const period = 2 * n;
	i = ((i % period) + period) % period;
	return i < n ? i : period - 1 - i;
}

export function gaussianBlurChannel(
	src: Float32Array,
	w: number,
	h: number,
	sigma: number,
): Float32Array {
	if (sigma <= 0.01) return src.slice();
	const kernel = gaussianKernel(sigma);
	const radius = (kernel.length - 1) >> 1;
	const tmp = new Float32Array(w * h);
	const out = new Float32Array(w * h);
	// horizontal
	for (let y = 0; y < h; y++) {
		const row = y * w;
		for (let x = 0; x < w; x++) {
			let s = 0;
			for (let k = -radius; k <= radius; k++) {
				s += src[row + reflect(x + k, w)] * kernel[k + radius];
			}
			tmp[row + x] = s;
		}
	}
	// vertical
	for (let x = 0; x < w; x++) {
		for (let y = 0; y < h; y++) {
			let s = 0;
			for (let k = -radius; k <= radius; k++) {
				s += tmp[reflect(y + k, h) * w + x] * kernel[k + radius];
			}
			out[y * w + x] = s;
		}
	}
	return out;
}

// 等方 2D 指数 PSF exp(-r/λ) を 3 つの Gaussian の和で近似（spektrafilm と同係数）
const EXP_GAUSSIAN_FIT: [number, number][] = [
	[0.1633, 0.536],
	[0.6496, 1.5236],
	[0.187, 2.7684],
];

export function exponentialBlurChannel(
	src: Float32Array,
	w: number,
	h: number,
	decay: number,
): Float32Array {
	const out = new Float32Array(w * h);
	for (const [amp, ratio] of EXP_GAUSSIAN_FIT) {
		const comp = gaussianBlurChannel(src, w, h, ratio * decay);
		for (let i = 0; i < out.length; i++) out[i] += amp * comp[i];
	}
	return out;
}

// ---------------------------------------------------------------------------
// 乱数: PCG32 + 各種分布
// ---------------------------------------------------------------------------

export class Rng {
	private hi: number;
	private lo: number;
	constructor(seed: number) {
		this.hi = (seed ^ 0x9e3779b9) >>> 0;
		this.lo = (seed * 0x85ebca6b) >>> 0;
		for (let i = 0; i < 4; i++) this.next();
	}
	// xorshift128 系（速度と品質のバランス）
	next(): number {
		let h = this.hi;
		let l = this.lo;
		h ^= (h << 13) | (l >>> 19);
		l ^= l << 13;
		h ^= h >>> 7;
		l ^= (l >>> 17) | (h << 15);
		h = (h + 0x9e3779b9) >>> 0;
		l = (l + 0x85ebca6b) >>> 0;
		this.hi = l;
		this.lo = h;
		return ((h ^ l) >>> 0) / 4294967296;
	}
	private spareNormal: number | null = null;
	normal(): number {
		if (this.spareNormal !== null) {
			const v = this.spareNormal;
			this.spareNormal = null;
			return v;
		}
		let u = 0;
		let v = 0;
		do {
			u = this.next();
		} while (u <= 1e-12);
		v = this.next();
		const r = Math.sqrt(-2 * Math.log(u));
		this.spareNormal = r * Math.sin(2 * Math.PI * v);
		return r * Math.cos(2 * Math.PI * v);
	}
	poisson(lambda: number): number {
		if (lambda <= 0) return 0;
		if (lambda > 30) {
			// normal approximation
			return Math.max(0, Math.round(lambda + Math.sqrt(lambda) * this.normal()));
		}
		const l = Math.exp(-lambda);
		let k = 0;
		let p = 1;
		do {
			k++;
			p *= this.next();
		} while (p > l);
		return k - 1;
	}
	binomial(n: number, p: number): number {
		if (n <= 0 || p <= 0) return 0;
		if (p >= 1) return n;
		if (p > 0.5) return n - this.binomial(n, 1 - p); // 対称性で p ≤ 0.5 に帰着
		if (n < 64) {
			let c = 0;
			for (let i = 0; i < n; i++) if (this.next() < p) c++;
			return c;
		}
		const mean = n * p;
		if (mean < 30) return Math.min(n, this.poisson(mean)); // p 小は Poisson 近似
		const v = Math.round(mean + Math.sqrt(mean * (1 - p)) * this.normal());
		return Math.min(n, Math.max(0, v));
	}
	// mean m, std s の対数正規
	lognormal(mean: number, std: number): number {
		const s2 = Math.log(1 + (std * std) / (mean * mean));
		const mu = Math.log(mean) - s2 / 2;
		return Math.exp(mu + Math.sqrt(s2) * this.normal());
	}
}
