// WebGPU バックエンド: pipeline.ts と同じ段を GPU で実行する。
// 段の順序・係数は CPU 実装と一対一に対応する（粒状の乱数系列のみ別）。

import { evalCdfModel, prepareCurves, type PreparedCurves } from "../curves";
import {
	D65_WHITE_XYZ,
	M_SRGB_TO_XYZ,
	adaptationMatrix,
	illuminantToXy,
	mat3Mul,
	xyToXYZ,
} from "../colorimetry";
import { curvesBeforeDirCouplers, dirCouplersMatrix } from "../couplers";
import { interp1 } from "../math";
import {
	FILM_PROFILES,
	PAPER_PROFILES,
	applyFilmSpecifics,
	common,
	getSpectraLut,
	getTcLut,
	midgrayCmyDensity,
	neutralCcValues,
} from "../pipeline";
import { enlargerIlluminant, printConstants } from "../print";
import { scanConstants } from "../scan";
import type { PipelineParams, Profile } from "../types";
import { GpuContext, Uniform } from "./device";

// exponentialBlurChannel と同じ 3 ガウシアン近似
const EXP_GAUSSIAN_FIT: [number, number][] = [
	[0.1633, 0.536],
	[0.6496, 1.5236],
	[0.187, 2.7684],
];

type Vec3 = [number, number, number];

// 縮小ぼかしの目標 σ（縮小後にこの程度になる k を選ぶ）。
// 小さくするほど速いが、箱縮小・双一次拡大の誤差が σ に対して相対的に効いてくる
const MIP_TARGET_SIGMA = 2.5;
// 縮小しすぎると双一次拡大の折れ目が見えるので、格子の粗さに上限を置く
const MIP_MAX_K = 8;

const f32 = (a: ArrayLike<number>) => Float32Array.from(a as number[]);

export class GpuBackend {
	private u = new Uniform();
	private pool: GPUBuffer[] = [];
	private inUse = new Set<GPUBuffer>();
	private capacity = 0;
	private bufIn!: GPUBuffer;
	private bufOut!: GPUBuffer;
	private readback!: GPUBuffer;
	private scalars: GPUBuffer;
	private partials!: GPUBuffer;
	private small: [GPUBuffer, GPUBuffer] | null = null;
	private smallCapacity = 0;
	private tcLuts = new Map<string, GPUBuffer>();
	private scratch = new Map<string, GPUBuffer>();
	private w = 0;
	private h = 0;
	private n = 0;

	private constructor(private ctx: GpuContext) {
		this.scalars = ctx.storage(4);
	}

	static async create(): Promise<GpuBackend | null> {
		const ctx = await GpuContext.create();
		return ctx ? new GpuBackend(ctx) : null;
	}

	// 1 画素あたり 3ch × f32。最大のバッファがデバイス上限に収まる画素数
	get maxPixels(): number {
		const { maxStorageBufferBindingSize, maxBufferSize } = this.ctx.device.limits;
		return Math.floor(Math.min(maxStorageBufferBindingSize, maxBufferSize) / 12);
	}

	// ---- バッファ管理 ------------------------------------------------------

	private ensure(w: number, h: number): void {
		this.w = w;
		this.h = h;
		this.n = w * h;
		// 縮小ぼかし用（最小の縮小率 k=2 に合わせた大きさ）
		const half = Math.ceil(w / 2) * Math.ceil(h / 2);
		if (!this.small || this.smallCapacity < half) {
			this.smallCapacity = half;
			this.small = [this.ctx.storage(3 * half), this.ctx.storage(3 * half)];
			this.ctx.clearBindGroups();
		}
		if (this.capacity >= this.n) return;
		this.capacity = this.n;
		this.pool = Array.from({ length: 5 }, () => this.ctx.storage(3 * this.n));
		this.bufIn = this.ctx.buffer(
			this.n * 4,
			GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
		);
		this.bufOut = this.ctx.buffer(
			this.n * 4,
			GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
		);
		this.readback = this.ctx.buffer(
			this.n * 4,
			GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
		);
		this.partials = this.ctx.storage(Math.ceil((3 * this.n) / 256));
		this.ctx.clearBindGroups();
	}

	private take(): GPUBuffer {
		for (const b of this.pool) {
			if (!this.inUse.has(b)) {
				this.inUse.add(b);
				return b;
			}
		}
		throw new Error("gpu buffer pool exhausted");
	}

	private free(...bufs: GPUBuffer[]): void {
		for (const b of bufs) this.inUse.delete(b);
	}

	// プロファイル由来の定数バッファ（内容が変わったときだけ書き直す）
	private constBuf(key: string, data: Float32Array): GPUBuffer {
		let buf = this.scratch.get(key);
		if (!buf || buf.size < data.byteLength) {
			buf = this.ctx.storage(data.length);
			this.scratch.set(key, buf);
			this.ctx.clearBindGroups();
		}
		this.ctx.device.queue.writeBuffer(buf, 0, data);
		return buf;
	}

	// ---- ぼかしヘルパ ------------------------------------------------------

	private blurGauss(
		pass: GPUComputePassEncoder,
		src: GPUBuffer,
		dst: GPUBuffer,
		tmp: GPUBuffer,
		sigmas: Vec3,
		weights: Vec3,
		accumulate: boolean,
		count = 3 * this.n,
	): void {
		// σ が大きいぶんは縮小してから掛ける（半径が線形に効くので効果が大きい）
		if (count === 3 * this.n) {
			const k = Math.min(
				Math.floor(Math.min(...sigmas) / MIP_TARGET_SIGMA),
				MIP_MAX_K,
			);
			if (k >= 2) {
				this.blurMip(pass, src, dst, sigmas, weights, accumulate, k);
				return;
			}
		}
		// チャンネル別カーネルを共通半径にゼロ詰めする（寄与は変わらない）
		const radii = sigmas.map((s) => (s <= 0.01 ? 0 : Math.max(1, Math.round(3 * s))));
		const radius = Math.max(1, ...radii);
		const taps = 2 * radius + 1;
		const kern = new Float32Array(3 * taps);
		for (let c = 0; c < 3; c++) {
			const s = sigmas[c];
			if (s <= 0.01) {
				kern[c * taps + radius] = 1; // 実質恒等（CPU も sigma≤0.01 は素通し）
				continue;
			}
			const r = radii[c];
			let total = 0;
			for (let i = -r; i <= r; i++) {
				const v = Math.exp(-0.5 * (i / s) * (i / s));
				kern[c * taps + i + radius] = v;
				total += v;
			}
			for (let i = -r; i <= r; i++) kern[c * taps + i + radius] /= total;
		}
		const base = this.ctx.pushFloats(kern);
		const { w, h, n } = this;
		const k = this.ctx.kernels;
		this.ctx.dispatch(
			pass,
			"blur",
			[src, tmp, k],
			this.u.reset(w, h, n).misc(0, radius, 0, base).vec(0, 1, 1, 1),
			count,
		);
		this.ctx.dispatch(
			pass,
			"blur",
			[tmp, dst, k],
			this.u
				.reset(w, h, n)
				.misc(1, radius, accumulate ? 1 : 0, base)
				.vec(0, weights[0], weights[1], weights[2]),
			count,
		);
	}

	// 1/k に縮小 → σ' で掛ける → 双一次で戻す。
	// 箱縮小（分散 k²/12）と双一次拡大（分散 k²/6）ぶんを σ' から差し引いて合わせる。
	private blurMip(
		pass: GPUComputePassEncoder,
		src: GPUBuffer,
		dst: GPUBuffer,
		sigmas: Vec3,
		weights: Vec3,
		accumulate: boolean,
		k: number,
	): void {
		const { w, h, n } = this;
		const [a, b] = this.small as [GPUBuffer, GPUBuffer];
		const wr = Math.ceil(w / k);
		const hr = Math.ceil(h / k);
		const nr = wr * hr;
		const u = this.u;
		const ctx = this.ctx;

		ctx.dispatch(pass, "downsample", [src, a], u.reset(wr, hr, nr).misc(k, w, h), 3 * nr);

		const inner = sigmas.map((s) => Math.sqrt(Math.max(s * s - (k * k) / 4, 0)) / k) as Vec3;
		const radii = inner.map((s) => Math.max(1, Math.round(3 * s)));
		const radius = Math.max(...radii);
		const taps = 2 * radius + 1;
		const kern = new Float32Array(3 * taps);
		for (let c = 0; c < 3; c++) {
			const s = inner[c];
			const r = radii[c];
			let total = 0;
			for (let i = -r; i <= r; i++) {
				const v = Math.exp(-0.5 * (i / s) * (i / s));
				kern[c * taps + i + radius] = v;
				total += v;
			}
			for (let i = -r; i <= r; i++) kern[c * taps + i + radius] /= total;
		}
		const base = ctx.pushFloats(kern);
		const kb = ctx.kernels;
		ctx.dispatch(
			pass,
			"blur",
			[a, b, kb],
			u.reset(wr, hr, nr).misc(0, radius, 0, base).vec(0, 1, 1, 1),
			3 * nr,
		);
		ctx.dispatch(
			pass,
			"blur",
			[b, a, kb],
			u.reset(wr, hr, nr).misc(1, radius, 0, base).vec(0, 1, 1, 1),
			3 * nr,
		);
		ctx.dispatch(
			pass,
			"upsample",
			[a, dst],
			u
				.reset(w, h, n)
				.misc(k, wr, hr, accumulate ? 1 : 0)
				.vec(0, weights[0], weights[1], weights[2]),
			3 * n,
		);
	}

	private blurExp(
		pass: GPUComputePassEncoder,
		src: GPUBuffer,
		dst: GPUBuffer,
		tmp: GPUBuffer,
		decays: Vec3,
		weights: Vec3,
		accumulate: boolean,
	): void {
		let acc = accumulate;
		for (const [amp, ratio] of EXP_GAUSSIAN_FIT) {
			this.blurGauss(
				pass,
				src,
				dst,
				tmp,
				decays.map((d) => ratio * d) as Vec3,
				weights.map((v) => v * amp) as Vec3,
				acc,
			);
			acc = true;
		}
	}

	// ---- 本体 --------------------------------------------------------------

	async process(
		rgba: Uint8ClampedArray,
		w: number,
		h: number,
		rawParams: PipelineParams,
	): Promise<Uint8ClampedArray> {
		const film = FILM_PROFILES[rawParams.filmStock];
		if (!film) throw new Error(`unknown film stock: ${rawParams.filmStock}`);
		if (w * h > this.maxPixels) {
			throw new Error(`image too large for this GPU: ${w}x${h} > ${this.maxPixels}px`);
		}
		const params = applyFilmSpecifics(rawParams, film);
		const positive = film.info.type === "positive";
		this.ensure(w, h);
		const { n } = this;
		const u = this.u;
		const ctx = this.ctx;
		const device = ctx.device;

		ctx.beginFrame();
		device.queue.writeBuffer(this.bufIn, 0, new Uint8Array(rgba.buffer, rgba.byteOffset, n * 4));

		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass();

		// 1. sRGB → リニア
		const linear = this.take();
		ctx.dispatch(pass, "linearize", [this.bufIn, linear], u.reset(w, h, n), n);

		// 2. 自動露出（総和リダクション → scalars[0] に露光倍率）
		const evScale = 2 ** params.exposureEv;
		if (params.autoExposure) {
			const sigma = 0.2;
			const m = Math.max(w, h);
			let sx = 0;
			let sy = 0;
			for (let x = 0; x < w; x++) {
				const nx = (x - w / 2) / m;
				sx += Math.exp(-(nx * nx) / (2 * sigma * sigma));
			}
			for (let y = 0; y < h; y++) {
				const ny = (y - h / 2) / m;
				sy += Math.exp(-(ny * ny) / (2 * sigma * sigma));
			}
			const groups = Math.ceil(n / 256);
			ctx.dispatch(
				pass,
				"reduceSum",
				[linear, this.partials],
				u.reset(w, h, n).vec(0, sigma),
				n,
			);
			ctx.dispatch(
				pass,
				"finishSum",
				[this.partials, this.scalars],
				u.reset(w, h, n).misc(groups).vec(0, sx * sy, evScale),
				256,
			);
		} else {
			device.queue.writeBuffer(this.scalars, 0, Float32Array.of(evScale));
		}

		// 3. 分光露光
		const refIlluminant =
			common.illuminants[film.info.reference_illuminant] ?? common.illuminants.D55;
		const refXy = illuminantToXy(refIlluminant, common.cmfs);
		const toRaw = mat3Mul(
			adaptationMatrix(D65_WHITE_XYZ, xyToXYZ(refXy[0], refXy[1]), "cat16"),
			M_SRGB_TO_XYZ,
		);
		const spectra = getSpectraLut();
		let tcLut = this.tcLuts.get(params.filmStock);
		if (!tcLut) {
			const data = getTcLut(params.filmStock, film);
			tcLut = ctx.storage(data.length);
			device.queue.writeBuffer(tcLut, 0, data);
			this.tcLuts.set(params.filmStock, tcLut);
		}
		const raw = this.take();
		ctx.dispatch(
			pass,
			"rgbToRaw",
			[linear, raw, tcLut, this.scalars],
			u.reset(w, h, n).misc(spectra.n).mat(toRaw),
			n,
		);
		this.free(linear);

		// 4. 光学効果
		const pixelSizeUm = (params.filmFormatMm * 1000) / Math.max(w, h);
		const hp = params.halation;
		if (hp.boostEv > 0) {
			const groups = Math.ceil((3 * n) / 256);
			ctx.dispatch(pass, "reduceMax", [raw, this.partials], u.reset(w, h, n), 3 * n);
			ctx.dispatch(
				pass,
				"finishMax",
				[this.partials, this.scalars],
				u.reset(w, h, n).misc(groups),
				256,
			);
			ctx.dispatch(
				pass,
				"boost",
				[raw, this.scalars],
				u.reset(w, h, n).vec(0, hp.boostEv, hp.boostRange, hp.protectEv, 0.184),
				3 * n,
			);
		}
		if (hp.active) {
			const tmp = this.take();
			const acc = this.take();
			if (hp.scatterAmount > 0) {
				const s = hp.scatterAmount;
				const core = hp.scatterCoreUm.map(
					(v) => (v * hp.scatterSpatialScale) / pixelSizeUm,
				) as Vec3;
				const tail = hp.scatterTailUm.map(
					(v) => (v * hp.scatterSpatialScale) / pixelSizeUm,
				) as Vec3;
				const wS = hp.scatterTailWeight;
				this.blurGauss(
					pass,
					raw,
					acc,
					tmp,
					core.map((v) => Math.max(v, 1e-6)) as Vec3,
					wS.map((v) => s * (1 - v)) as Vec3,
					false,
				);
				this.blurExp(
					pass,
					raw,
					acc,
					tmp,
					tail.map((v) => Math.max(v, 1e-6)) as Vec3,
					wS.map((v) => s * v) as Vec3,
					true,
				);
				ctx.dispatch(
					pass,
					"combine",
					[acc, raw],
					u.reset(w, h, n).vec(0, 1 - s, 1 - s, 1 - s).vec(1, 1, 1, 1),
					3 * n,
				);
			}
			const nb = hp.halationNBounces;
			if (nb >= 1 && hp.halationAmount > 0) {
				let decaySum = 0;
				for (let k = 1; k <= nb; k++) decaySum += hp.halationBounceDecay ** (k - 1);
				const aTot = hp.halationStrength.map((v) => v * hp.halationAmount) as Vec3;
				for (let k = 1; k <= nb; k++) {
					const wk = hp.halationBounceDecay ** (k - 1) / decaySum;
					const sigma = hp.halationFirstSigmaUm.map((v) =>
						Math.max((v * hp.halationSpatialScale * Math.sqrt(k)) / pixelSizeUm, 1e-6),
					) as Vec3;
					this.blurGauss(
						pass,
						raw,
						acc,
						tmp,
						sigma,
						aTot.map((v) => wk * v) as Vec3,
						k > 1,
					);
				}
				const norm = aTot.map((v) => (hp.halationRenormalize ? 1 / (1 + v) : 1)) as Vec3;
				ctx.dispatch(
					pass,
					"combine",
					[acc, raw],
					u.reset(w, h, n).vec3(0, norm).vec3(1, norm),
					3 * n,
				);
			}
			this.free(tmp, acc);
		}

		// 5. 現像（特性曲線 → DIR カプラー → 粒状）
		const curves = prepareCurves(film);
		const le = curves.logExposure;
		const curveX0 = le[0];
		const curveInvDx = (le.length - 1) / (le[le.length - 1] - le[0]);
		const logRaw = this.take();
		ctx.dispatch(pass, "log10", [raw, logRaw], u.reset(w, h, n), 3 * n);
		this.free(raw);

		const curveLut = this.constBuf(
			`curve:${params.filmStock}`,
			flatten3(curves.normalizedTable),
		);
		let density = this.take();
		ctx.dispatch(
			pass,
			"develop",
			[logRaw, density, curveLut],
			u.reset(w, h, n).misc(le.length).vec(0, curveX0, curveInvDx),
			3 * n,
		);

		if (params.dirCouplers.active) {
			const matrix = dirCouplersMatrix(params.dirCouplers);
			const curves0 = curvesBeforeDirCouplers(curves, matrix, positive);
			const corr = this.take();
			ctx.dispatch(
				pass,
				"dirCorrection",
				[density, corr],
				u
					.reset(w, h, n)
					.misc(positive ? 1 : 0)
					.vec3(0, curves.dMax)
					.vec(1, params.dirCouplers.highExposureShift)
					.mat(matrix),
				n,
			);
			this.free(density);
			const diffused = this.take();
			const p = params.dirCouplers;
			if (p.diffusionSizeUm > 0 && pixelSizeUm > 0) {
				const sigma = p.diffusionSizeUm / pixelSizeUm;
				const tailPx = p.diffusionTailUm / pixelSizeUm;
				const tw = p.diffusionTailWeight;
				const tmp = this.take();
				this.blurGauss(
					pass,
					corr,
					diffused,
					tmp,
					[sigma, sigma, sigma],
					[1 - tw, 1 - tw, 1 - tw],
					false,
				);
				this.blurExp(
					pass,
					corr,
					diffused,
					tmp,
					[tailPx, tailPx, tailPx],
					[tw, tw, tw],
					true,
				);
				this.free(tmp);
			} else {
				ctx.dispatch(
					pass,
					"combine",
					[corr, diffused],
					u.reset(w, h, n).vec(1, 1, 1, 1),
					3 * n,
				);
			}
			this.free(corr);
			density = this.take();
			const lut0 = this.constBuf(
				`curve0:${params.filmStock}`,
				flatten3(curves0.map((c) => c.ys)),
			);
			ctx.dispatch(
				pass,
				"redevelop",
				[logRaw, density, lut0, diffused],
				u.reset(w, h, n).misc(le.length).vec(0, curveX0, curveInvDx),
				3 * n,
			);
			this.free(diffused);
		}
		this.free(logRaw);

		density = this.applyGrain(pass, density, film, curves, params, pixelSizeUm, positive);

		// 6. リバーサルはそのままスキャン、ネガはプリントしてからスキャン
		let viewed = density;
		let viewProfile: Profile = film;
		if (!positive) {
			const paper = PAPER_PROFILES[params.paperStock];
			if (!paper) throw new Error(`unknown paper stock: ${params.paperStock}`);
			const cc = neutralCcValues(params.paperStock, params.filmStock);
			const pc = printConstants({
				film,
				paper,
				common,
				printIlluminant: enlargerIlluminant(
					common.illuminants["TH-KG3"],
					common.dichroic_filters_cmy,
					[cc[0], cc[1] + params.mFilterShift, cc[2] + params.yFilterShift],
				),
				midgrayCmy: midgrayCmyDensity(params, film, curves),
				printExposure: params.printExposure,
			});
			const model = paper.data.density_curves_model;
			if (!model) throw new Error("paper profile has no density_curves_model");
			const paperLut = this.constBuf(
				`paperCurve:${params.paperStock}`,
				cdfModelLut(model, paper.info.type),
			);
			const printed = this.take();
			ctx.dispatch(
				pass,
				"print",
				[
					density,
					printed,
					paperLut,
					this.constBuf(`filmDye:${params.filmStock}`, f32(pc.chDen)),
					this.constBuf(`illumSens:${params.filmStock}:${params.paperStock}`, f32(pc.illumSens)),
				],
				u
					.reset(w, h, n)
					.misc(CDF_LUT_N, 0, ...liveRange(pc.illumSens))
					.vec(0, -CDF_LUT_HALF, (CDF_LUT_N - 1) / (2 * CDF_LUT_HALF))
					.vec(1, pc.factor),
				n,
			);
			this.free(density);
			viewed = printed;
			viewProfile = paper;
		}

		// 7. 観察・スキャン
		const sc = scanConstants(viewProfile, common);
		const xyz = this.take();
		ctx.dispatch(
			pass,
			"scanXyz",
			[
				viewed,
				xyz,
				this.constBuf(`viewDye:${viewProfile.info.stock}`, f32(sc.chDen)),
				this.constBuf(`eCmf:${viewProfile.info.stock}`, f32(sc.eCmf)),
			],
			u.reset(w, h, n).misc(0, 0, ...liveRange(sc.eCmf)),
			n,
		);
		this.free(viewed);

		const glarePercent = positive ? 0 : params.glarePercent;
		if (glarePercent > 0) {
			const glare = this.take();
			const tmp = this.take();
			ctx.dispatch(
				pass,
				"lognormalField",
				[glare],
				u.reset(w, h, n).misc(777, n).vec(0, glarePercent, 0.7 * glarePercent),
				n,
			);
			this.blurGauss(pass, glare, glare, tmp, [0.5, 0.5, 0.5], [1, 1, 1], false, n);
			ctx.dispatch(
				pass,
				"applyGlare",
				[glare, xyz],
				u.reset(w, h, n).vec3(0, sc.illumXyz),
				n,
			);
			this.free(glare, tmp);
		}

		ctx.dispatch(
			pass,
			"xyzToRgb",
			[xyz],
			u.reset(w, h, n).vec(0, 0.97, 0.8).mat(sc.toSrgb),
			n,
		);

		const [unsharpSigma, unsharpAmount] = params.scannerUnsharp;
		if (unsharpSigma > 0 && unsharpAmount > 0) {
			const blurred = this.take();
			const tmp = this.take();
			this.blurGauss(
				pass,
				xyz,
				blurred,
				tmp,
				[unsharpSigma, unsharpSigma, unsharpSigma],
				[1, 1, 1],
				false,
			);
			const a = unsharpAmount;
			ctx.dispatch(
				pass,
				"combine",
				[blurred, xyz],
				u.reset(w, h, n).vec(0, 1 + a, 1 + a, 1 + a).vec(1, -a, -a, -a),
				3 * n,
			);
			this.free(blurred, tmp);
		}

		ctx.dispatch(pass, "encode", [xyz, this.bufOut], u.reset(w, h, n), n);
		this.free(xyz);

		pass.end();
		enc.copyBufferToBuffer(this.bufOut, 0, this.readback, 0, n * 4);
		ctx.flushUniforms();
		device.queue.submit([enc.finish()]);

		await this.readback.mapAsync(GPUMapMode.READ, 0, n * 4);
		const out = new Uint8ClampedArray(
			new Uint8Array(this.readback.getMappedRange(0, n * 4)),
		);
		this.readback.unmap();
		return out;
	}

	// 粒状: 層別の粒子モデル + ミクロ構造クランピング
	private applyGrain(
		pass: GPUComputePassEncoder,
		density: GPUBuffer,
		film: Profile,
		curves: PreparedCurves,
		params: PipelineParams,
		pixelSizeUm: number,
		positive: boolean,
	): GPUBuffer {
		const g = params.grain;
		const layersData = film.data.density_curves_layers;
		if (!g.active || !layersData) return density;
		const { w, h, n } = this;
		const u = this.u;
		const ctx = this.ctx;

		const nLe = layersData.length;
		const dMaxLayers = [
			[0, 0, 0],
			[0, 0, 0],
			[0, 0, 0],
		];
		for (let j = 0; j < nLe; j++) {
			for (let l = 0; l < 3; l++) {
				for (let c = 0; c < 3; c++) {
					const v = layersData[j][l][c];
					if (v !== null && !Number.isNaN(v) && v > dMaxLayers[l][c]) {
						dMaxLayers[l][c] = v;
					}
				}
			}
		}
		const dMaxTotal = [0, 1, 2].map(
			(c) => dMaxLayers[0][c] + dMaxLayers[1][c] + dMaxLayers[2][c],
		);

		const pixelArea = pixelSizeUm * pixelSizeUm;
		// 総濃度 → 層別濃度の一様 LUT（CPU の interp1 を濃度軸で焼き直したもの）
		const dHi = Math.max(...curves.dMax);
		const lutInvDx = (GRAIN_LUT_N - 1) / dHi;
		const field = this.take();
		const grain = this.take();
		const tmp = this.take();
		const acc = this.take();

		for (let l = 0; l < 3; l++) {
			const fraction = [0, 1, 2].map((c) => dMaxLayers[l][c] / dMaxTotal[c]);
			const dMinLayer = fraction.map((f, c) => f * g.densityMin[c]);
			const dMaxLayer = dMinLayer.map((d, c) => dMaxLayers[l][c] + d) as Vec3;
			const nParticles = fraction.map(
				(f, c) =>
					(pixelArea * f) / (g.particleAreaUm2 * g.particleScale[c] * g.particleScaleLayers[l]),
			) as Vec3;

			const lut = new Float32Array(3 * GRAIN_LUT_N);
			const ys = new Float64Array(nLe);
			for (let c = 0; c < 3; c++) {
				const xs = curves.normalizedTable[c];
				const signed = positive ? Float64Array.from(xs, (v) => -v) : xs;
				for (let j = 0; j < nLe; j++) {
					const v = layersData[j][l][c];
					ys[j] = v === null || Number.isNaN(v) ? 0 : v;
				}
				for (let j = 0; j < GRAIN_LUT_N; j++) {
					const d = j / lutInvDx;
					lut[c * GRAIN_LUT_N + j] =
						interp1(positive ? -d : d, signed, ys) + dMinLayer[c];
				}
			}

			ctx.dispatch(
				pass,
				"grainLayer",
				[density, grain, this.constBuf(`grainLut${l}:${film.info.stock}`, lut)],
				u
					.reset(w, h, n)
					.misc(GRAIN_LUT_N, 12345 + l * 977)
					.vec(0, 0, lutInvDx)
					.vec3(1, dMaxLayer)
					.vec3(2, nParticles)
					.vec3(3, g.uniformity),
				3 * n,
			);
			if (g.blurDyeCloudsUm > 0) {
				const sigma = dMaxLayer.map(
					(d, c) => g.blurDyeCloudsUm * Math.sqrt(d / nParticles[c]),
				) as Vec3;
				this.blurGauss(pass, grain, acc, tmp, sigma, [1, 1, 1], l > 0);
			} else {
				ctx.dispatch(
					pass,
					"combine",
					[grain, acc],
					u.reset(w, h, n).vec(0, l > 0 ? 1 : 0, l > 0 ? 1 : 0, l > 0 ? 1 : 0).vec(1, 1, 1, 1),
					3 * n,
				);
			}
		}
		this.free(density);

		// ミクロ構造クランピング（対数正規の乗算変調）
		const msBlurPx = g.microStructure[0] / pixelSizeUm;
		const msSigma = (g.microStructure[1] * 0.001) / pixelSizeUm;
		if (msSigma > 0.05) {
			ctx.dispatch(
				pass,
				"lognormalField",
				[grain],
				u
					.reset(w, h, n)
					.misc(12900, 3 * n)
					.vec(0, 1, msSigma),
				3 * n,
			);
			let clump = grain;
			if (msBlurPx > 0.4) {
				this.blurGauss(pass, grain, field, tmp, [msBlurPx, msBlurPx, msBlurPx], [1, 1, 1], false);
				clump = field;
			}
			ctx.dispatch(pass, "mulInto", [clump, acc], u.reset(w, h, n), 3 * n);
		}

		// density_min を戻し、最終ぼかし（src は使わないので grain をダミーに束ねる）
		const dm = g.densityMin;
		ctx.dispatch(
			pass,
			"combine",
			[grain, acc],
			u
				.reset(w, h, n)
				.vec(0, 1, 1, 1)
				.vec(2, -dm[0], -dm[1], -dm[2]),
			3 * n,
		);
		let out = acc;
		if (g.blur > 0) {
			this.blurGauss(pass, acc, grain, tmp, [g.blur, g.blur, g.blur], [1, 1, 1], false);
			out = grain;
		}
		this.free(field, tmp, out === acc ? grain : acc);
		return out;
	}
}

const CDF_LUT_N = 1024;
const GRAIN_LUT_N = 1024;
const CDF_LUT_HALF = 6;

function cdfModelLut(
	model: NonNullable<Profile["data"]["density_curves_model"]>,
	type: "negative" | "positive",
): Float32Array {
	const out = new Float32Array(3 * CDF_LUT_N);
	for (let c = 0; c < 3; c++) {
		for (let i = 0; i < CDF_LUT_N; i++) {
			const x = -CDF_LUT_HALF + (2 * CDF_LUT_HALF * i) / (CDF_LUT_N - 1);
			out[c * CDF_LUT_N + i] = evalCdfModel(x, model, c, type);
		}
	}
	return out;
}

// 分光積分で寄与が 0 の波長（測定範囲外）を両端から詰める。結果は変わらない
function liveRange(weights: Float64Array): [number, number] {
	const n = weights.length / 3;
	const dead = (l: number) =>
		weights[l * 3] === 0 && weights[l * 3 + 1] === 0 && weights[l * 3 + 2] === 0;
	let lo = 0;
	while (lo < n && dead(lo)) lo++;
	let hi = n;
	while (hi > lo && dead(hi - 1)) hi--;
	return [lo, hi];
}

function flatten3(tables: ArrayLike<number>[]): Float32Array {
	const len = tables[0].length;
	const out = new Float32Array(3 * len);
	for (let c = 0; c < 3; c++) for (let i = 0; i < len; i++) out[c * len + i] = tables[c][i];
	return out;
}
