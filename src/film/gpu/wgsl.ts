// WGSL シェーダ集。CPU 実装（src/film/*.ts）と同じ式・同じ境界処理を移植したもの。
// 画像は planar 配置の array<f32>（チャンネル c は c*N から N 要素）。
// バインド 0 は全シェーダ共通の uniform（U）で、残りは各シェーダ固有のストレージ。

// 共通ヘッダ。dims = (w, h, N, strideY)、strideY は 2D ディスパッチの行幅。
const COMMON = /* wgsl */ `
struct U {
	dims: vec4<u32>,
	misc: vec4<u32>,
	p0: vec4<f32>,
	p1: vec4<f32>,
	p2: vec4<f32>,
	p3: vec4<f32>,
	m0: vec4<f32>,
	m1: vec4<f32>,
	m2: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: U;

const LOG2_10 = 3.321928094887362;
const INV_LOG2_10 = 0.30102999566398120;

// 10^-d と log10。exp2/log2 は多くの GPU で native 命令になる
fn pow10neg(d: f32) -> f32 { return exp2(-d * LOG2_10); }
fn log10(v: f32) -> f32 { return log2(v) * INV_LOG2_10; }

fn gidx(g: vec3<u32>) -> u32 { return g.x + g.y * u.dims.w; }
fn npix() -> u32 { return u.dims.z; }

fn finite(v: f32) -> bool { return v == v && abs(v) < 3.0e38; }

fn reflectIdx(i: i32, n: i32) -> i32 {
	if (i >= 0 && i < n) { return i; }
	let period = 2 * n;
	var j = i % period;
	if (j < 0) { j += period; }
	if (j < n) { return j; }
	return period - 1 - j;
}

// PCG ベースの乱数（CPU の Rng とは別系列。分布は同じ）
fn rngNext(st: ptr<function, u32>) -> f32 {
	*st = *st * 747796405u + 2891336453u;
	var word = ((*st >> ((*st >> 28u) + 4u)) ^ *st) * 277803737u;
	word = (word >> 22u) ^ word;
	return f32(word) * 2.3283064365386963e-10;
}
fn rngInit(a: u32, b: u32) -> u32 {
	var v = a * 747796405u + b * 2891336453u + 0x9e3779b9u;
	v = ((v >> 16u) ^ v) * 0x45d9f3bu;
	v = ((v >> 16u) ^ v) * 0x45d9f3bu;
	return (v >> 16u) ^ v;
}
fn rngNormal(st: ptr<function, u32>) -> f32 {
	let a = max(rngNext(st), 1e-12);
	let b = rngNext(st);
	return sqrt(-2.0 * log(a)) * cos(6.283185307179586 * b);
}
fn rngPoisson(st: ptr<function, u32>, lambda: f32) -> f32 {
	if (lambda <= 0.0) { return 0.0; }
	if (lambda > 30.0) { return max(0.0, round(lambda + sqrt(lambda) * rngNormal(st))); }
	let l = exp(-lambda);
	var k = 0.0;
	var p = 1.0;
	loop {
		k += 1.0;
		p *= rngNext(st);
		if (p <= l || k > 300.0) { break; }
	}
	return k - 1.0;
}
fn rngBinomial(st: ptr<function, u32>, n: f32, p0: f32) -> f32 {
	if (n <= 0.0 || p0 <= 0.0) { return 0.0; }
	if (p0 >= 1.0) { return n; }
	var p = p0;
	var flip = false;
	if (p > 0.5) { p = 1.0 - p; flip = true; }
	var res = 0.0;
	if (n < 64.0) {
		let ni = i32(n);
		for (var i = 0; i < ni; i++) {
			if (rngNext(st) < p) { res += 1.0; }
		}
	} else {
		let mean = n * p;
		if (mean < 30.0) {
			res = min(n, rngPoisson(st, mean));
		} else {
			res = clamp(round(mean + sqrt(mean * (1.0 - p)) * rngNormal(st)), 0.0, n);
		}
	}
	if (flip) { return n - res; }
	return res;
}
fn rngLognormal(st: ptr<function, u32>, mean: f32, sd: f32) -> f32 {
	let s2 = log(1.0 + (sd * sd) / (mean * mean));
	let mu = log(mean) - s2 * 0.5;
	return exp(mu + sqrt(s2) * rngNormal(st));
}
`;

// --- 入出力 -----------------------------------------------------------------

const LINEARIZE = /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

fn srgbDecode(v: f32) -> f32 {
	if (v <= 0.04045) { return v / 12.92; }
	return pow((v + 0.055) / 1.055, 2.4);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = gidx(g);
	let n = npix();
	if (i >= n) { return; }
	let word = src[i];
	dst[i] = srgbDecode(f32(word & 255u) / 255.0);
	dst[n + i] = srgbDecode(f32((word >> 8u) & 255u) / 255.0);
	dst[2u * n + i] = srgbDecode(f32((word >> 16u) & 255u) / 255.0);
}
`;

const ENCODE = /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

fn srgbEncode(v: f32) -> f32 {
	if (v <= 0.0) { return 0.0; }
	if (v >= 1.0) { return 1.0; }
	if (v <= 0.0031308) { return v * 12.92; }
	return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}
fn toByte(v: f32) -> u32 {
	return u32(clamp(round(srgbEncode(v) * 255.0), 0.0, 255.0));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = gidx(g);
	let n = npix();
	if (i >= n) { return; }
	dst[i] = toByte(src[i]) | (toByte(src[n + i]) << 8u) |
		(toByte(src[2u * n + i]) << 16u) | 0xff000000u;
}
`;

// --- 自動露出（中央重点測光の総和リダクション）------------------------------

const REDUCE_SUM = /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> partials: array<f32>;

var<workgroup> sdata: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
	@builtin(global_invocation_id) g: vec3<u32>,
	@builtin(local_invocation_id) l: vec3<u32>,
	@builtin(workgroup_id) wg: vec3<u32>,
) {
	let i = gidx(g);
	let n = npix();
	var v = 0.0;
	if (i < n) {
		let w = u.dims.x;
		let h = u.dims.y;
		let y = i / w;
		let x = i - y * w;
		let m = f32(max(w, h));
		let nx = (f32(x) - f32(w) * 0.5) / m;
		let ny = (f32(y) - f32(h) * 0.5) / m;
		let sig = u.p0.x;
		let wgt = exp(-(nx * nx + ny * ny) / (2.0 * sig * sig));
		let lum = 0.2126 * src[i] + 0.7152 * src[n + i] + 0.0722 * src[2u * n + i];
		v = lum * wgt;
	}
	sdata[l.x] = v;
	workgroupBarrier();
	for (var s = 128u; s > 0u; s >>= 1u) {
		if (l.x < s) { sdata[l.x] += sdata[l.x + s]; }
		workgroupBarrier();
	}
	if (l.x == 0u) { partials[wg.x + wg.y * (u.dims.w / 256u)] = sdata[0]; }
}
`;

// scalars[0] = 露光倍率、scalars[1] = raw 最大値
const FINISH_SUM = /* wgsl */ `
@group(0) @binding(1) var<storage, read> partials: array<f32>;
@group(0) @binding(2) var<storage, read_write> scalars: array<f32>;

var<workgroup> sdata: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) l: vec3<u32>) {
	let cnt = u.misc.x;
	var acc = 0.0;
	var i = l.x;
	loop {
		if (i >= cnt) { break; }
		acc += partials[i];
		i += 256u;
	}
	sdata[l.x] = acc;
	workgroupBarrier();
	for (var s = 128u; s > 0u; s >>= 1u) {
		if (l.x < s) { sdata[l.x] += sdata[l.x + s]; }
		workgroupBarrier();
	}
	if (l.x == 0u) {
		let sum = sdata[0];
		var scale = u.p0.y;
		let exposure = sum / u.p0.x / 0.184;
		if (exposure > 0.0 && finite(exposure)) { scale = u.p0.y / exposure; }
		scalars[0] = scale;
	}
}
`;

const REDUCE_MAX = /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> partials: array<f32>;

var<workgroup> sdata: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
	@builtin(global_invocation_id) g: vec3<u32>,
	@builtin(local_invocation_id) l: vec3<u32>,
	@builtin(workgroup_id) wg: vec3<u32>,
) {
	let i = gidx(g);
	var v = 0.0;
	if (i < 3u * npix()) { v = src[i]; }
	sdata[l.x] = v;
	workgroupBarrier();
	for (var s = 128u; s > 0u; s >>= 1u) {
		if (l.x < s) { sdata[l.x] = max(sdata[l.x], sdata[l.x + s]); }
		workgroupBarrier();
	}
	if (l.x == 0u) { partials[wg.x + wg.y * (u.dims.w / 256u)] = sdata[0]; }
}
`;

const FINISH_MAX = /* wgsl */ `
@group(0) @binding(1) var<storage, read> partials: array<f32>;
@group(0) @binding(2) var<storage, read_write> scalars: array<f32>;

var<workgroup> sdata: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) l: vec3<u32>) {
	let cnt = u.misc.x;
	var acc = 0.0;
	var i = l.x;
	loop {
		if (i >= cnt) { break; }
		acc = max(acc, partials[i]);
		i += 256u;
	}
	sdata[l.x] = acc;
	workgroupBarrier();
	for (var s = 128u; s > 0u; s >>= 1u) {
		if (l.x < s) { sdata[l.x] = max(sdata[l.x], sdata[l.x + s]); }
		workgroupBarrier();
	}
	if (l.x == 0u) { scalars[1] = sdata[0]; }
}
`;

// --- 分光露光 ---------------------------------------------------------------

const RGB_TO_RAW = /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> tcLut: array<f32>;
@group(0) @binding(4) var<storage, read> scalars: array<f32>;

fn catmull(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
	return p1 + 0.5 * t * (p2 - p0 +
		t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 +
			t * (3.0 * (p1 - p2) + p3 - p0)));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = gidx(g);
	let n = npix();
	if (i >= n) { return; }
	let rgb = vec3<f32>(src[i], src[n + i], src[2u * n + i]);
	let xyz = vec3<f32>(dot(u.m0.xyz, rgb), dot(u.m1.xyz, rgb), dot(u.m2.xyz, rgb));
	let b = xyz.x + xyz.y + xyz.z;
	if (b <= 1e-10) {
		dst[i] = 0.0;
		dst[n + i] = 0.0;
		dst[2u * n + i] = 0.0;
		return;
	}
	let cx = xyz.x / b;
	let cy = xyz.y / b;
	let tx = clamp((1.0 - cx) * (1.0 - cx), 0.0, 1.0);
	let ty = clamp(cy / max(1.0 - cx, 1e-10), 0.0, 1.0);

	let ln = i32(u.misc.x);
	let fx = tx * f32(ln - 1);
	let fy = ty * f32(ln - 1);
	let ix = i32(floor(fx));
	let iy = i32(floor(fy));
	let dx = fx - f32(ix);
	let dy = fy - f32(iy);
	let scale = scalars[0];
	var rows: array<f32, 4>;
	for (var c = 0u; c < 3u; c++) {
		for (var m = -1; m <= 2; m++) {
			let r = clamp(ix + m, 0, ln - 1);
			let base = u32(r * ln);
			let p0 = tcLut[(base + u32(clamp(iy - 1, 0, ln - 1))) * 3u + c];
			let p1 = tcLut[(base + u32(clamp(iy, 0, ln - 1))) * 3u + c];
			let p2 = tcLut[(base + u32(clamp(iy + 1, 0, ln - 1))) * 3u + c];
			let p3 = tcLut[(base + u32(clamp(iy + 2, 0, ln - 1))) * 3u + c];
			rows[m + 1] = catmull(p0, p1, p2, p3, dy);
		}
		let v = catmull(rows[0], rows[1], rows[2], rows[3], dx);
		dst[c * n + i] = max(v * b, 0.0) * scale;
	}
}
`;

// --- ハイライトブースト -----------------------------------------------------

const BOOST = /* wgsl */ `
@group(0) @binding(1) var<storage, read_write> buf: array<f32>;
@group(0) @binding(2) var<storage, read> scalars: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = gidx(g);
	if (i >= 3u * npix()) { return; }
	let maxRaw = scalars[1];
	if (maxRaw <= 0.0) { return; }
	let boostEv = u.p0.x;
	let a = pow(28.0, 1.0 - u.p0.y);
	let rawX0 = clamp(u.p0.w * exp2(u.p0.z), 0.0, maxRaw);
	if (rawX0 == maxRaw) { return; }
	let x0 = rawX0 / maxRaw;
	let denom = exp(a * (1.0 - x0)) - a * (1.0 - x0) - 1.0;
	if (denom <= 0.0) { return; }
	let k = (exp2(boostEv) - 1.0) / denom;
	let x = buf[i];
	if (x > rawX0) {
		let dx = (x - rawX0) / maxRaw;
		buf[i] = x + k * maxRaw * (exp(a * dx) - a * dx - 1.0);
	}
}
`;

// --- 分離型ぼかし -----------------------------------------------------------
// misc = (axis, radius, accumulate, kernelBase)、p0 = チャンネル別の重み

const BLUR = /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> kern: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = gidx(g);
	let n = npix();
	if (i >= 3u * n) { return; }
	let c = i / n;
	let j = i - c * n;
	let w = i32(u.dims.x);
	let h = i32(u.dims.y);
	let y = i32(j) / w;
	let x = i32(j) - y * w;
	let r = i32(u.misc.y);
	let kbase = u.misc.w + c * u32(2 * r + 1);
	let cn = c * n;
	var s = 0.0;
	if (u.misc.x == 0u) {
		let row = cn + u32(y * w);
		for (var k = -r; k <= r; k++) {
			s += src[row + u32(reflectIdx(x + k, w))] * kern[kbase + u32(k + r)];
		}
	} else {
		for (var k = -r; k <= r; k++) {
			s += src[cn + u32(reflectIdx(y + k, h) * w + x)] * kern[kbase + u32(k + r)];
		}
	}
	let wgt = u.p0[c];
	if (u.misc.z == 1u) { dst[i] += wgt * s; } else { dst[i] = wgt * s; }
}
`;

// --- 縮小ぼかし -------------------------------------------------------------
// σ が大きいぼかしは 1/k に縮小して σ/k で掛け、戻す。誤差は箱縮小と双一次拡大の
// 分だけ広がるので、σ' = √(σ² − k²/4)/k で先に差し引いておく（ホスト側で計算）。

const DOWNSAMPLE = /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = gidx(g);
	let nr = npix();
	if (i >= 3u * nr) { return; }
	let c = i / nr;
	let j = i - c * nr;
	let wr = u.dims.x;
	let y = j / wr;
	let x = j - y * wr;
	let k = u.misc.x;
	let wf = u.misc.y;
	let hf = u.misc.z;
	let base = c * wf * hf;
	var s = 0.0;
	var cnt = 0.0;
	for (var dy = 0u; dy < k; dy++) {
		let yy = y * k + dy;
		if (yy >= hf) { break; }
		for (var dx = 0u; dx < k; dx++) {
			let xx = x * k + dx;
			if (xx >= wf) { break; }
			s += src[base + yy * wf + xx];
			cnt += 1.0;
		}
	}
	dst[i] = s / max(cnt, 1.0);
}
`;

const UPSAMPLE = /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = gidx(g);
	let nf = npix();
	if (i >= 3u * nf) { return; }
	let c = i / nf;
	let j = i - c * nf;
	let wf = i32(u.dims.x);
	let y = i32(j) / wf;
	let x = i32(j) - y * wf;
	let k = f32(u.misc.x);
	let wr = i32(u.misc.y);
	let hr = i32(u.misc.z);
	// 縮小画素の中心は (x + 0.5)/k − 0.5
	let fx = (f32(x) + 0.5) / k - 0.5;
	let fy = (f32(y) + 0.5) / k - 0.5;
	let x0 = i32(floor(fx));
	let y0 = i32(floor(fy));
	let tx = fx - f32(x0);
	let ty = fy - f32(y0);
	let xa = clamp(x0, 0, wr - 1);
	let xb = clamp(x0 + 1, 0, wr - 1);
	let ya = clamp(y0, 0, hr - 1);
	let yb = clamp(y0 + 1, 0, hr - 1);
	let base = u32(c) * u32(wr * hr);
	let v =
		(1.0 - tx) * (1.0 - ty) * src[base + u32(ya * wr + xa)] +
		tx * (1.0 - ty) * src[base + u32(ya * wr + xb)] +
		(1.0 - tx) * ty * src[base + u32(yb * wr + xa)] +
		tx * ty * src[base + u32(yb * wr + xb)];
	let wgt = u.p0[c];
	if (u.misc.w == 1u) { dst[i] += wgt * v; } else { dst[i] = wgt * v; }
}
`;

// --- 汎用の要素演算 ---------------------------------------------------------
// dst = p0[c]*dst + p1[c]*src + p2[c]

const COMBINE = /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = gidx(g);
	let n = npix();
	if (i >= 3u * n) { return; }
	let c = i / n;
	dst[i] = u.p0[c] * dst[i] + u.p1[c] * src[i] + u.p2[c];
}
`;

const MUL_INTO = /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = gidx(g);
	if (i >= 3u * npix()) { return; }
	dst[i] *= src[i];
}
`;

const LOG10 = /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = gidx(g);
	if (i >= 3u * npix()) { return; }
	dst[i] = log10(max(src[i], 0.0) + 1e-10);
}
`;

// --- 特性曲線 ---------------------------------------------------------------
// p0 = (x0, invDx)、misc.x = テーブル長

const CURVE_LUT_FN = /* wgsl */ `
fn curveAt(c: u32, x: f32) -> f32 {
	let len = u.misc.x;
	let base = c * len;
	let f = (x - u.p0.x) * u.p0.y;
	if (f <= 0.0) { return lut[base]; }
	if (f >= f32(len - 1u)) { return lut[base + len - 1u]; }
	let i = u32(floor(f));
	let t = f - f32(i);
	return lut[base + i] + t * (lut[base + i + 1u] - lut[base + i]);
}
`;

const DEVELOP = /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> lut: array<f32>;
${CURVE_LUT_FN}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = gidx(g);
	let n = npix();
	if (i >= 3u * n) { return; }
	dst[i] = curveAt(i / n, src[i]);
}
`;

// --- DIR カプラー -----------------------------------------------------------

const DIR_CORRECTION = /* wgsl */ `
@group(0) @binding(1) var<storage, read> density: array<f32>;
@group(0) @binding(2) var<storage, read_write> corr: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = gidx(g);
	let n = npix();
	if (i >= n) { return; }
	let shift = u.p1.x;
	var silver: vec3<f32>;
	for (var k = 0u; k < 3u; k++) {
		var d = density[k * n + i];
		if (u.misc.x == 1u) { d = u.p0[k] - d; }
		if (shift > 0.0) { d += shift * d * d; }
		silver[k] = d;
	}
	corr[i] = dot(silver, vec3<f32>(u.m0.x, u.m1.x, u.m2.x));
	corr[n + i] = dot(silver, vec3<f32>(u.m0.y, u.m1.y, u.m2.y));
	corr[2u * n + i] = dot(silver, vec3<f32>(u.m0.z, u.m1.z, u.m2.z));
}
`;

const REDEVELOP = /* wgsl */ `
@group(0) @binding(1) var<storage, read> logRaw: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> lut: array<f32>;
@group(0) @binding(4) var<storage, read> corr: array<f32>;
${CURVE_LUT_FN}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = gidx(g);
	let n = npix();
	if (i >= 3u * n) { return; }
	dst[i] = curveAt(i / n, logRaw[i] - corr[i]);
}
`;

// --- 粒状 -------------------------------------------------------------------

// 総濃度 → 層別濃度（一様 LUT）→ 粒子モデル をまとめて 1 パスで
const GRAIN_LAYER = /* wgsl */ `
@group(0) @binding(1) var<storage, read> density: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> lut: array<f32>;
${CURVE_LUT_FN}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = gidx(g);
	let n = npix();
	if (i >= 3u * n) { return; }
	let c = i / n;
	// 層濃度（density_min 込み。LUT に畳み込んである）
	let field = curveAt(c, density[i]);
	let densityMax = u.p1[c];
	let nParticles = u.p2[c];
	let odParticle = densityMax / nParticles;
	let p = clamp(field / densityMax, 1e-6, 1.0 - 1e-6);
	let saturation = 1.0 - p * u.p3[c] * (1.0 - 1e-6);
	var st = rngInit(i, u.misc.y);
	let seeds = rngPoisson(&st, nParticles / saturation);
	dst[i] = rngBinomial(&st, seeds, p) * odParticle * saturation;
}
`;

const LOGNORMAL_FIELD = /* wgsl */ `
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = gidx(g);
	if (i >= u.misc.y) { return; }
	var st = rngInit(i, u.misc.x);
	dst[i] = rngLognormal(&st, u.p0.x, u.p0.y);
}
`;

// --- プリント露光 -----------------------------------------------------------

const PRINT = /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> lut: array<f32>;
@group(0) @binding(4) var<storage, read> chDen: array<f32>;
@group(0) @binding(5) var<storage, read> illumSens: array<f32>;
${CURVE_LUT_FN}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = gidx(g);
	let n = npix();
	if (i >= n) { return; }
	let cmy = vec3<f32>(src[i], src[n + i], src[2u * n + i]);
	var raw = vec3<f32>(0.0);
	for (var l = u.misc.z; l < u.misc.w; l++) {
		let d = dot(cmy, vec3<f32>(chDen[l * 3u], chDen[l * 3u + 1u], chDen[l * 3u + 2u]));
		let t = pow10neg(d);
		raw += t * vec3<f32>(illumSens[l * 3u], illumSens[l * 3u + 1u], illumSens[l * 3u + 2u]);
	}
	let factor = u.p1.x;
	for (var c = 0u; c < 3u; c++) {
		let logRaw = log10(max(raw[c] * factor, 0.0) + 1e-10);
		dst[c * n + i] = curveAt(c, logRaw);
	}
}
`;

// --- スキャン / 観察 --------------------------------------------------------

const SCAN_XYZ = /* wgsl */ `
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> chDen: array<f32>;
@group(0) @binding(4) var<storage, read> eCmf: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = gidx(g);
	let n = npix();
	if (i >= n) { return; }
	let cmy = vec3<f32>(src[i], src[n + i], src[2u * n + i]);
	var xyz = vec3<f32>(0.0);
	for (var l = u.misc.z; l < u.misc.w; l++) {
		let d = dot(cmy, vec3<f32>(chDen[l * 3u], chDen[l * 3u + 1u], chDen[l * 3u + 2u]));
		let t = pow10neg(d);
		xyz += t * vec3<f32>(eCmf[l * 3u], eCmf[l * 3u + 1u], eCmf[l * 3u + 2u]);
	}
	dst[i] = xyz.x;
	dst[n + i] = xyz.y;
	dst[2u * n + i] = xyz.z;
}
`;

const APPLY_GLARE = /* wgsl */ `
@group(0) @binding(1) var<storage, read> glare: array<f32>;
@group(0) @binding(2) var<storage, read_write> xyz: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = gidx(g);
	let n = npix();
	if (i >= n) { return; }
	let gv = glare[i] / 100.0;
	xyz[i] += gv * u.p0.x;
	xyz[n + i] += gv * u.p0.y;
	xyz[2u * n + i] += gv * u.p0.z;
}
`;

// XYZ → sRGB（色順応込み）＋ Oklab ガマット圧縮
const XYZ_TO_RGB = /* wgsl */ `
@group(0) @binding(1) var<storage, read_write> buf: array<f32>;

fn cbrtf(x: f32) -> f32 { return sign(x) * pow(abs(x), 1.0 / 3.0); }
fn pow3(v: f32) -> f32 { return v * v * v; }

fn toOklab(c: vec3<f32>) -> vec3<f32> {
	let l = cbrtf(0.4122214708 * c.r + 0.5363325363 * c.g + 0.0514459929 * c.b);
	let m = cbrtf(0.2119034982 * c.r + 0.6806995451 * c.g + 0.1073969566 * c.b);
	let s = cbrtf(0.0883024619 * c.r + 0.2817188376 * c.g + 0.6299787005 * c.b);
	return vec3<f32>(
		0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
		1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
		0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
	);
}

fn fromOklab(lab: vec3<f32>) -> vec3<f32> {
	let l = pow3(lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z);
	let m = pow3(lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z);
	let s = pow3(lab.x - 0.0894841775 * lab.y - 1.291485548 * lab.z);
	return vec3<f32>(
		4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
		-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
		-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s,
	);
}

fn inGamut(c: vec3<f32>, eps: f32) -> bool {
	return c.r >= -eps && c.r <= 1.0 + eps &&
		c.g >= -eps && c.g <= 1.0 + eps &&
		c.b >= -eps && c.b <= 1.0 + eps;
}

fn maxChroma(L: f32, cosH: f32, sinH: f32, cUpper: f32) -> f32 {
	var lo = 0.0;
	var hi = cUpper;
	for (var i = 0; i < 16; i++) {
		let mid = (lo + hi) * 0.5;
		if (inGamut(fromOklab(vec3<f32>(L, mid * cosH, mid * sinH)), 1e-4)) {
			lo = mid;
		} else {
			hi = mid;
		}
	}
	return lo;
}

fn rolloffHigh(v: f32, threshold: f32) -> f32 {
	if (v <= threshold) { return v; }
	let range = 1.0 - threshold;
	return threshold + range * (1.0 - exp(-(v - threshold) / range));
}

fn compressChroma(c: f32, cMax: f32, knee: f32) -> f32 {
	let c0 = knee * cMax;
	if (c <= c0) { return c; }
	let range = cMax - c0;
	if (range <= 1e-9) { return c0; }
	return c0 + range * (1.0 - exp(-(c - c0) / range));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = gidx(g);
	let n = npix();
	if (i >= n) { return; }
	let xyz = vec3<f32>(buf[i], buf[n + i], buf[2u * n + i]);
	let rgb = vec3<f32>(dot(u.m0.xyz, xyz), dot(u.m1.xyz, xyz), dot(u.m2.xyz, xyz));

	let knee = u.p0.y;
	let lab = toOklab(rgb);
	let L0 = lab.x;
	let L = rolloffHigh(L0, u.p0.x);
	var outRgb: vec3<f32>;
	if (!finite(L) || L <= 0.0) {
		outRgb = vec3<f32>(0.0);
	} else {
		let c = length(lab.yz);
		if (c < 1e-6) {
			outRgb = clamp(fromOklab(vec3<f32>(L, 0.0, 0.0)), vec3<f32>(0.0), vec3<f32>(1.0));
		} else {
			// 明度不変かつクロマを 1/knee 倍してもガマット内なら恒等
			if (L == L0 && inGamut(rgb, 0.0) &&
				inGamut(fromOklab(vec3<f32>(L, lab.y / knee, lab.z / knee)), 1e-4)) {
				outRgb = rgb;
			} else {
				let cosH = lab.y / c;
				let sinH = lab.z / c;
				let cMax = maxChroma(L, cosH, sinH, max(c, 0.4));
				let cNew = compressChroma(c, cMax, knee);
				outRgb = clamp(
					fromOklab(vec3<f32>(L, cosH * cNew, sinH * cNew)),
					vec3<f32>(0.0), vec3<f32>(1.0),
				);
			}
		}
	}
	buf[i] = outRgb.r;
	buf[n + i] = outRgb.g;
	buf[2u * n + i] = outRgb.b;
}
`;

export const SHADERS: Record<string, string> = {
	linearize: COMMON + LINEARIZE,
	encode: COMMON + ENCODE,
	reduceSum: COMMON + REDUCE_SUM,
	finishSum: COMMON + FINISH_SUM,
	reduceMax: COMMON + REDUCE_MAX,
	finishMax: COMMON + FINISH_MAX,
	rgbToRaw: COMMON + RGB_TO_RAW,
	boost: COMMON + BOOST,
	blur: COMMON + BLUR,
	downsample: COMMON + DOWNSAMPLE,
	upsample: COMMON + UPSAMPLE,
	combine: COMMON + COMBINE,
	mulInto: COMMON + MUL_INTO,
	log10: COMMON + LOG10,
	develop: COMMON + DEVELOP,
	dirCorrection: COMMON + DIR_CORRECTION,
	redevelop: COMMON + REDEVELOP,
	grainLayer: COMMON + GRAIN_LAYER,
	lognormalField: COMMON + LOGNORMAL_FIELD,
	print: COMMON + PRINT,
	scanXyz: COMMON + SCAN_XYZ,
	applyGlare: COMMON + APPLY_GLARE,
	xyzToRgb: COMMON + XYZ_TO_RGB,
};

// 各シェーダのストレージバインド構成（'r' = read-only, 'w' = read_write、binding 1 から）
export const LAYOUTS: Record<string, string> = {
	linearize: "rw",
	encode: "rw",
	reduceSum: "rw",
	finishSum: "rw",
	reduceMax: "rw",
	finishMax: "rw",
	rgbToRaw: "rwrr",
	boost: "wr",
	blur: "rwr",
	downsample: "rw",
	upsample: "rw",
	combine: "rw",
	mulInto: "rw",
	log10: "rw",
	develop: "rwr",
	dirCorrection: "rw",
	redevelop: "rwrr",
	grainLayer: "rwr",
	lognormalField: "w",
	print: "rwrrr",
	scanXyz: "rwrr",
	applyGlare: "rw",
	xyzToRgb: "w",
};
