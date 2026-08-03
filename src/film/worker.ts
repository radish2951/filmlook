// Web Worker: パイプラインをメインスレッド外で実行する。
// WebGPU が使えれば GPU バックエンド、無ければ CPU 実装にフォールバックする。

import { GpuBackend } from "./gpu/backend";
import { initSimulator, processImage } from "./pipeline";
import type { PipelineParams } from "./types";

interface ProcessRequest {
	id: number;
	w: number;
	h: number;
	rgba: Uint8ClampedArray;
	params: PipelineParams;
}

let gpu: GpuBackend | null = null;

// 初期化が済んだら UI に能力を伝える（扱える解像度の上限がバックエンドで違う）
const ready = (async () => {
	await initSimulator();
	try {
		gpu = await GpuBackend.create();
	} catch {
		gpu = null;
	}
	self.postMessage({ type: "ready", gpu: gpu !== null, maxPixels: gpu?.maxPixels ?? 0 });
})();

// GPU バックエンドは 1 フレームぶんの状態を使い回すので、要求は直列化する
let queue: Promise<void> = Promise.resolve();

self.onmessage = (e: MessageEvent<ProcessRequest>) => {
	queue = queue.then(() => handle(e.data));
};

async function handle(req: ProcessRequest): Promise<void> {
	const { id, w, h, rgba, params } = req;
	try {
		await ready;
		const t0 = performance.now();
		let backend = "cpu";
		let out: { w: number; h: number; rgba: Uint8ClampedArray };
		if (gpu) {
			try {
				out = { w, h, rgba: await gpu.process(rgba, w, h, params) };
				backend = "gpu";
			} catch (err) {
				console.warn("GPU バックエンドで失敗、CPU に切り替えます:", err);
				gpu = null;
				out = processImage(rgba, w, h, params);
			}
		} else {
			out = processImage(rgba, w, h, params);
		}
		const elapsedMs = performance.now() - t0;
		self.postMessage(
			{ id, ok: true, w: out.w, h: out.h, rgba: out.rgba, elapsedMs, backend },
			{ transfer: [out.rgba.buffer] },
		);
	} catch (err) {
		self.postMessage({ id, ok: false, error: String(err) });
	}
}
