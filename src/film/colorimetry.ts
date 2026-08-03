// 色彩基盤: sRGB⇔linear、RGB⇔XYZ、von Kries 色順応（CAT16/CAT02）

export type Mat3 = number[]; // row-major 9 elements

export const M_SRGB_TO_XYZ: Mat3 = [
	0.4123908, 0.35758434, 0.18048079,
	0.21263901, 0.71516868, 0.07219232,
	0.01933082, 0.11919478, 0.95053215,
];

export const M_XYZ_TO_SRGB: Mat3 = [
	3.24096994, -1.53738318, -0.49861076,
	-0.96924364, 1.8759675, 0.04155506,
	0.05563008, -0.20397696, 1.05697151,
];

const M_CAT16: Mat3 = [
	0.401288, 0.650173, -0.051461,
	-0.250268, 1.204414, 0.045854,
	-0.002079, 0.048952, 0.953127,
];

const M_CAT02: Mat3 = [
	0.7328, 0.4296, -0.1624,
	-0.7036, 1.6975, 0.0061,
	0.003, 0.0136, 0.9834,
];

export function mat3Mul(a: Mat3, b: Mat3): Mat3 {
	const r = new Array(9).fill(0);
	for (let i = 0; i < 3; i++)
		for (let j = 0; j < 3; j++)
			for (let k = 0; k < 3; k++) r[i * 3 + j] += a[i * 3 + k] * b[k * 3 + j];
	return r;
}

export function mat3Inv(m: Mat3): Mat3 {
	const [a, b, c, d, e, f, g, h, i] = m;
	const A = e * i - f * h;
	const B = -(d * i - f * g);
	const C = d * h - e * g;
	const det = a * A + b * B + c * C;
	return [
		A / det, -(b * i - c * h) / det, (b * f - c * e) / det,
		B / det, (a * i - c * g) / det, -(a * f - c * d) / det,
		C / det, -(a * h - b * g) / det, (a * e - b * d) / det,
	];
}

export function mat3ApplyVec(m: Mat3, v: [number, number, number]): [number, number, number] {
	return [
		m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
		m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
		m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
	];
}

export function srgbDecode(v: number): number {
	return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
}

export function srgbEncode(v: number): number {
	if (v <= 0) return 0;
	if (v >= 1) return 1;
	return v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055;
}

export function xyToXYZ(x: number, y: number): [number, number, number] {
	return [x / y, 1, (1 - x - y) / y];
}

// von Kries 色順応行列
export function adaptationMatrix(
	srcWhiteXYZ: [number, number, number],
	dstWhiteXYZ: [number, number, number],
	cat: "cat16" | "cat02" = "cat16",
): Mat3 {
	const M = cat === "cat16" ? M_CAT16 : M_CAT02;
	const s = mat3ApplyVec(M, srcWhiteXYZ);
	const d = mat3ApplyVec(M, dstWhiteXYZ);
	const scale: Mat3 = [
		d[0] / s[0], 0, 0,
		0, d[1] / s[1], 0,
		0, 0, d[2] / s[2],
	];
	return mat3Mul(mat3Inv(M), mat3Mul(scale, M));
}

// 分光分布から白色点 xy を求める（spektrafilm _illuminant_to_xy と同じ流儀）
export function illuminantToXy(
	illuminant: ArrayLike<number>,
	cmfs: number[][],
): [number, number] {
	let X = 0;
	let Y = 0;
	let Z = 0;
	for (let i = 0; i < cmfs.length; i++) {
		X += illuminant[i] * cmfs[i][0];
		Y += illuminant[i] * cmfs[i][1];
		Z += illuminant[i] * cmfs[i][2];
	}
	const s = X + Y + Z;
	return [X / s, Y / s];
}

export const D65_WHITE_XYZ: [number, number, number] = xyToXYZ(0.3127, 0.329);
