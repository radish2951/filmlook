export type Vec3 = [number, number, number];

// HxW planar float image, 3 channels
export interface PlanarImage {
	w: number;
	h: number;
	ch: [Float32Array, Float32Array, Float32Array];
}

export function createPlanar(w: number, h: number): PlanarImage {
	return {
		w,
		h,
		ch: [
			new Float32Array(w * h),
			new Float32Array(w * h),
			new Float32Array(w * h),
		],
	};
}

export function clonePlanar(img: PlanarImage): PlanarImage {
	return {
		w: img.w,
		h: img.h,
		ch: [
			img.ch[0].slice(),
			img.ch[1].slice(),
			img.ch[2].slice(),
		],
	};
}

export interface DensityCurvesModel {
	model_type: string;
	centers: number[][]; // [ch][layer]
	amplitudes: number[][];
	sigmas: number[][];
}

export interface ProfileInfo {
	stock: string;
	name: string;
	type: "negative" | "positive";
	densitometer: string;
	reference_illuminant: string;
	viewing_illuminant: string;
	target_print?: string;
}

export interface ProfileData {
	wavelengths: number[];
	log_sensitivity: (number | null)[][]; // [81][3]
	channel_density: (number | null)[][]; // [81][3] CMY dye spectral densities
	base_density: (number | null)[]; // [81] incl. orange mask
	log_exposure: number[]; // [256]
	density_curves: (number | null)[][]; // [256][3]
	density_curves_layers?: (number | null)[][][]; // [256][layer3][ch3]
	density_curves_model?: DensityCurvesModel;
	hanatos2025_adaptation_window_params?: number[];
}

export interface Profile {
	info: ProfileInfo;
	data: ProfileData;
}

export interface CommonData {
	wavelengths: number[];
	cmfs: number[][]; // [81][3]
	illuminants: Record<string, number[]>;
	dichroic_filters_cmy: number[][]; // [81][3] transmittance, columns C,M,Y
}

export interface GrainParams {
	active: boolean;
	particleAreaUm2: number;
	particleScale: Vec3; // per channel (RGB layer)
	particleScaleLayers: Vec3; // per sublayer (fast, mid, slow)
	densityMin: Vec3;
	uniformity: Vec3;
	blur: number; // px
	blurDyeCloudsUm: number;
	microStructure: [number, number]; // (blur um, sigma nm)
}

export interface HalationParams {
	active: boolean;
	scatterAmount: number;
	scatterSpatialScale: number;
	halationAmount: number;
	halationSpatialScale: number;
	scatterCoreUm: Vec3;
	scatterTailUm: Vec3;
	scatterTailWeight: Vec3;
	halationStrength: Vec3;
	halationFirstSigmaUm: Vec3;
	halationNBounces: number;
	halationBounceDecay: number;
	halationRenormalize: boolean;
	boostEv: number;
	boostRange: number;
	protectEv: number;
}

export interface DirCouplersParams {
	active: boolean;
	amount: number;
	matrixSelf: Vec3; // diagonal gammas
	matrixInter: [[number, number], [number, number], [number, number]]; // r->gb, g->rb, b->rg
	diffusionSizeUm: number;
	diffusionTailUm: number;
	diffusionTailWeight: number;
	highExposureShift: number;
}

export interface PipelineParams {
	filmStock: string;
	paperStock: string;
	exposureEv: number;
	autoExposure: boolean;
	filmFormatMm: number; // long edge of the gate
	printExposure: number;
	yFilterShift: number;
	mFilterShift: number;
	glarePercent: number;
	grain: GrainParams;
	halation: HalationParams;
	dirCouplers: DirCouplersParams;
	scannerUnsharp: [number, number]; // sigma, amount
}

export const defaultGrain: GrainParams = {
	active: true,
	particleAreaUm2: 0.2,
	particleScale: [1.6, 1.6, 3.2],
	particleScaleLayers: [2.0, 1.0, 0.5],
	densityMin: [0.03, 0.03, 0.03],
	uniformity: [0.97, 0.99, 0.97],
	blur: 0.65,
	blurDyeCloudsUm: 1.0,
	microStructure: [0.2, 30],
};

export const defaultHalation: HalationParams = {
	active: true,
	scatterAmount: 1.0,
	scatterSpatialScale: 1.0,
	halationAmount: 1.0,
	halationSpatialScale: 1.0,
	scatterCoreUm: [2.2, 2.0, 1.6],
	scatterTailUm: [9.3, 9.7, 9.1],
	scatterTailWeight: [0.78, 0.65, 0.67],
	halationStrength: [0.05, 0.015, 0.0],
	halationFirstSigmaUm: [65, 65, 65],
	halationNBounces: 3,
	halationBounceDecay: 0.5,
	halationRenormalize: true,
	boostEv: 0.0,
	boostRange: 0.3,
	protectEv: 4.0,
};

export const defaultDirCouplers: DirCouplersParams = {
	active: true,
	amount: 1.0,
	matrixSelf: [0.341, 0.324, 0.273],
	matrixInter: [
		[0.355, 0.305],
		[0.154, 0.358],
		[0.171, 0.225],
	],
	diffusionSizeUm: 20.0,
	diffusionTailUm: 200.0,
	diffusionTailWeight: 0.06,
	highExposureShift: 0.0,
};

export const defaultParams: PipelineParams = {
	filmStock: "kodak_portra_400",
	paperStock: "kodak_portra_endura",
	exposureEv: 0.0,
	autoExposure: true,
	filmFormatMm: 35.0,
	printExposure: 1.0,
	yFilterShift: 0.0,
	mFilterShift: 0.0,
	glarePercent: 0.03,
	grain: defaultGrain,
	halation: defaultHalation,
	dirCouplers: defaultDirCouplers,
	scannerUnsharp: [0.7, 0.7],
};
