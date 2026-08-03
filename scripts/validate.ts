// 検証ハーネス: グレーランプのγカスケード確認と PPM 画像の一括処理
// 実行: npx tsx scripts/validate.ts ramp
//       npx tsx scripts/validate.ts image <in.ppm> <out.ppm> [filmStock]

import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import {
	initSimulatorFromBuffer,
	processImage,
} from "../src/film/pipeline";
import { defaultParams, type PipelineParams } from "../src/film/types";
import { srgbEncode, srgbDecode } from "../src/film/colorimetry";

const here = dirname(fileURLToPath(import.meta.url));
const lutBuf = readFileSync(join(here, "../src/film/data/spectra_lut.bin"));
initSimulatorFromBuffer(
	lutBuf.buffer.slice(lutBuf.byteOffset, lutBuf.byteOffset + lutBuf.byteLength),
);

function readPpm(path: string): { w: number; h: number; rgba: Uint8ClampedArray } {
	const buf = readFileSync(path);
	if (buf[0] !== 0x50 || buf[1] !== 0x36) throw new Error("not a P6 PPM");
	// header: P6 <w> <h> <max>\n
	let pos = 2;
	const tokens: number[] = [];
	while (tokens.length < 3) {
		while (pos < buf.length && (buf[pos] === 32 || buf[pos] === 10 || buf[pos] === 13 || buf[pos] === 9)) pos++;
		if (buf[pos] === 0x23) {
			while (buf[pos] !== 10) pos++;
			continue;
		}
		let v = 0;
		while (pos < buf.length && buf[pos] >= 48 && buf[pos] <= 57) {
			v = v * 10 + (buf[pos] - 48);
			pos++;
		}
		tokens.push(v);
	}
	pos++; // single whitespace after maxval
	const [w, h] = tokens;
	const rgba = new Uint8ClampedArray(w * h * 4);
	for (let i = 0; i < w * h; i++) {
		rgba[i * 4] = buf[pos + i * 3];
		rgba[i * 4 + 1] = buf[pos + i * 3 + 1];
		rgba[i * 4 + 2] = buf[pos + i * 3 + 2];
		rgba[i * 4 + 3] = 255;
	}
	return { w, h, rgba };
}

function writePpm(path: string, w: number, h: number, rgba: Uint8ClampedArray): void {
	const header = Buffer.from(`P6\n${w} ${h}\n255\n`);
	const body = Buffer.alloc(w * h * 3);
	for (let i = 0; i < w * h; i++) {
		body[i * 3] = rgba[i * 4];
		body[i * 3 + 1] = rgba[i * 4 + 1];
		body[i * 3 + 2] = rgba[i * 4 + 2];
	}
	writeFileSync(path, Buffer.concat([header, body]));
}

function cleanParams(overrides: Partial<PipelineParams> = {}): PipelineParams {
	// 決定論的検証のため空間効果・確率効果を切る
	return {
		...defaultParams,
		autoExposure: false,
		grain: { ...defaultParams.grain, active: false },
		halation: { ...defaultParams.halation, active: false },
		glarePercent: 0,
		scannerUnsharp: [0, 0],
		...overrides,
	};
}

function rampTest() {
	// EV -4..+4 のニュートラルランプ（ミッドグレー基準）
	const N = 33;
	const w = N;
	const h = 1;
	const rgba = new Uint8ClampedArray(w * h * 4);
	const evs: number[] = [];
	for (let i = 0; i < N; i++) {
		const ev = -4 + (8 * i) / (N - 1);
		evs.push(ev);
		const lin = 0.184 * 2 ** ev;
		const v = Math.round(srgbEncode(Math.min(lin, 1)) * 255);
		rgba[i * 4] = v;
		rgba[i * 4 + 1] = v;
		rgba[i * 4 + 2] = v;
		rgba[i * 4 + 3] = 255;
	}
	const out = processImage(rgba, w, h, cleanParams());
	console.log("EV\tin_lin\tout_R\tout_G\tout_B\tout_lin_Y");
	const rows: { ev: number; y: number }[] = [];
	for (let i = 0; i < N; i++) {
		const r = srgbDecode(out.rgba[i * 4] / 255);
		const g = srgbDecode(out.rgba[i * 4 + 1] / 255);
		const b = srgbDecode(out.rgba[i * 4 + 2] / 255);
		const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
		rows.push({ ev: evs[i], y });
		console.log(
			`${evs[i].toFixed(2)}\t${(0.184 * 2 ** evs[i]).toFixed(4)}\t${(r).toFixed(4)}\t${g.toFixed(4)}\t${b.toFixed(4)}\t${y.toFixed(4)}`,
		);
	}
	// 中間調の実効ガンマ（log-log 勾配、EV ±1）
	const yAt = (ev: number) => {
		const row = rows.reduce((a, b) => (Math.abs(b.ev - ev) < Math.abs(a.ev - ev) ? b : a));
		return row.y;
	};
	const gamma =
		(Math.log10(yAt(1)) - Math.log10(yAt(-1))) / (Math.log10(2 ** 1) - Math.log10(2 ** -1));
	console.log(`\n実効ガンマ（EV±1 中間調, 表示リニア）: ${gamma.toFixed(2)}`);
	console.log(`ミッドグレー出力 Y: ${yAt(0).toFixed(3)} (入力 0.184)`);
	// 単調性チェック
	let monotonic = true;
	for (let i = 1; i < rows.length; i++) if (rows[i].y < rows[i - 1].y - 1e-4) monotonic = false;
	console.log(`単調性: ${monotonic ? "OK" : "NG"}`);
}

const mode = process.argv[2] ?? "ramp";
if (mode === "ramp") {
	rampTest();
} else if (mode === "image") {
	const [, , , inPath, outPath, filmStock] = process.argv;
	const { w, h, rgba } = readPpm(inPath);
	const params: PipelineParams = {
		...defaultParams,
		...(filmStock ? { filmStock } : {}),
	};
	const t0 = Date.now();
	const out = processImage(rgba, w, h, params);
	console.log(`processed ${w}x${h} in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
	writePpm(outPath, out.w, out.h, out.rgba);
} else {
	throw new Error(`unknown mode: ${mode}`);
}
