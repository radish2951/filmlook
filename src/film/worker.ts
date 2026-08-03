// Web Worker: パイプラインをメインスレッド外で実行する

import { initSimulator, processImage } from "./pipeline";
import type { PipelineParams } from "./types";

interface ProcessRequest {
	id: number;
	w: number;
	h: number;
	rgba: Uint8ClampedArray;
	params: PipelineParams;
}

const ready = initSimulator();

self.onmessage = async (e: MessageEvent<ProcessRequest>) => {
	const { id, w, h, rgba, params } = e.data;
	try {
		await ready;
		const t0 = performance.now();
		const result = processImage(rgba, w, h, params);
		const elapsedMs = performance.now() - t0;
		self.postMessage(
			{ id, ok: true, w: result.w, h: result.h, rgba: result.rgba, elapsedMs },
			{ transfer: [result.rgba.buffer] },
		);
	} catch (err) {
		self.postMessage({ id, ok: false, error: String(err) });
	}
};
