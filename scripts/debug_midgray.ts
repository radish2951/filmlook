// TS 実装のミッドグレー中間値ダンプ（reference_debug.py と突き合わせる）
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import {
	FILM_PROFILES,
	PAPER_PROFILES,
	initSimulatorFromBuffer,
} from "../src/film/pipeline";
import { buildTcLut, parseSpectraLut, singleRgbToRaw } from "../src/film/spectral";
import { prepareCurves, developSimple, developWithCdfModel } from "../src/film/curves";
import { applyDirCouplers } from "../src/film/couplers";
import { dyeDensities, enlargerIlluminant } from "../src/film/print";
import { defaultDirCouplers, type PlanarImage } from "../src/film/types";
import commonJson from "../src/film/data/common.json";
import neutralJson from "../src/film/data/neutral_print_filters.json";
import type { CommonData } from "../src/film/types";

const here = dirname(fileURLToPath(import.meta.url));
const lutBuf = readFileSync(join(here, "../src/film/data/spectra_lut.bin"));
const spectra = parseSpectraLut(
	lutBuf.buffer.slice(lutBuf.byteOffset, lutBuf.byteOffset + lutBuf.byteLength),
);
initSimulatorFromBuffer(
	lutBuf.buffer.slice(lutBuf.byteOffset, lutBuf.byteOffset + lutBuf.byteLength),
);

const common = commonJson as unknown as CommonData;
const film = FILM_PROFILES.kodak_portra_400;
const paper = PAPER_PROFILES.kodak_portra_endura;

const tcLut = buildTcLut(
	spectra,
	film.data.log_sensitivity,
	film.data.hanatos2025_adaptation_window_params,
	common.illuminants[film.info.reference_illuminant],
	common.wavelengths,
);

const raw = singleRgbToRaw(
	[0.184, 0.184, 0.184],
	tcLut,
	spectra.n,
	common.illuminants[film.info.reference_illuminant],
	common.cmfs,
);
console.log("raw midgray:", raw);

const mk = (v: [number, number, number]): PlanarImage => ({
	w: 1,
	h: 1,
	ch: [Float32Array.of(v[0]), Float32Array.of(v[1]), Float32Array.of(v[2])],
});
const logRaw = mk([
	Math.log10(raw[0] + 1e-10),
	Math.log10(raw[1] + 1e-10),
	Math.log10(raw[2] + 1e-10),
]);

const curves = prepareCurves(film);
let density = developSimple(logRaw, curves.normalized);
density = applyDirCouplers(density, logRaw, 10, curves, defaultDirCouplers, false);
console.log("density_cmy (DIR):", [
	density.ch[0][0],
	density.ch[1][0],
	density.ch[2][0],
]);

const neutral = (neutralJson as Record<string, Record<string, Record<string, number[]>>>)
	.kodak_portra_endura["TH-KG3"].kodak_portra_400;
console.log("neutral CC:", neutral);

const printIlluminant = enlargerIlluminant(
	common.illuminants["TH-KG3"],
	common.dichroic_filters_cmy,
	[neutral[0], neutral[1], neutral[2]],
);

// paper raw（正規化前）
const nWl = common.wavelengths.length;
const paperSens = new Float64Array(nWl * 3);
for (let l = 0; l < nWl; l++) {
	for (let c = 0; c < 3; c++) {
		const v = paper.data.log_sensitivity[l][c];
		paperSens[l * 3 + c] = v === null || Number.isNaN(v) ? 0 : 10 ** v;
	}
}
const filmDye = dyeDensities(film);
function paperRaw(cmy: [number, number, number]): [number, number, number] {
	let r = 0;
	let g = 0;
	let b = 0;
	for (let l = 0; l < nWl; l++) {
		let d = filmDye.base[l];
		for (let c = 0; c < 3; c++) {
			d += cmy[c] * filmDye.chDen[l * 3 + c];
		}
		const light = printIlluminant[l] * Math.exp(-d * Math.LN10);
		r += light * paperSens[l * 3];
		g += light * paperSens[l * 3 + 1];
		b += light * paperSens[l * 3 + 2];
	}
	return [r, g, b];
}
const rawPrint = paperRaw([density.ch[0][0], density.ch[1][0], density.ch[2][0]]);
console.log("paper raw (pre-norm):", rawPrint);

const midDensitySimple = developSimple(logRaw, curves.raw);
const midCmy: [number, number, number] = [
	midDensitySimple.ch[0][0],
	midDensitySimple.ch[1][0],
	midDensitySimple.ch[2][0],
];
console.log("midgray density (simple raw curves):", midCmy);
const rawMid = paperRaw(midCmy);
const geo = Math.exp(
	(Math.log(rawMid[0]) + Math.log(rawMid[1]) + Math.log(rawMid[2])) / 3,
);
console.log("paper raw midgray:", rawMid, "geomean:", geo);

const logRawPrint = mk([
	Math.log10(rawPrint[0] / geo + 1e-10),
	Math.log10(rawPrint[1] / geo + 1e-10),
	Math.log10(rawPrint[2] / geo + 1e-10),
]);
console.log("paper log raw (norm):", [
	logRawPrint.ch[0][0],
	logRawPrint.ch[1][0],
	logRawPrint.ch[2][0],
]);

const paperDensity = developWithCdfModel(
	logRawPrint,
	paper.data.density_curves_model!,
	paper.info.type,
);
console.log("paper density:", [
	paperDensity.ch[0][0],
	paperDensity.ch[1][0],
	paperDensity.ch[2][0],
]);

// XYZ
const view = common.illuminants[paper.info.viewing_illuminant];
let norm = 0;
for (let l = 0; l < nWl; l++) norm += view[l] * common.cmfs[l][1];
let X = 0;
let Y = 0;
let Z = 0;
const paperDye = dyeDensities(paper);
for (let l = 0; l < nWl; l++) {
	let d = paperDye.base[l];
	for (let c = 0; c < 3; c++) {
		d += paperDensity.ch[c][0] * paperDye.chDen[l * 3 + c];
	}
	const t = (view[l] * Math.exp(-d * Math.LN10)) / norm;
	X += t * common.cmfs[l][0];
	Y += t * common.cmfs[l][1];
	Z += t * common.cmfs[l][2];
}
console.log("XYZ:", [X, Y, Z]);
