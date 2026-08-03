import type React from "react";
import { useCallback, useEffect, useRef, useState } from "react";
import { defaultParams, type PipelineParams } from "./film/types";

// [id, 表示名, リバーサルか]
const FILMS = [
	["kodak_portra_160", "Kodak Portra 160", false],
	["kodak_portra_400", "Kodak Portra 400", false],
	["kodak_portra_800", "Kodak Portra 800", false],
	["kodak_ektar_100", "Kodak Ektar 100", false],
	["kodak_gold_200", "Kodak Gold 200", false],
	["kodak_ultramax_400", "Kodak UltraMax 400", false],
	["kodak_vision3_50d", "Kodak Vision3 50D", false],
	["kodak_vision3_200t", "Kodak Vision3 200T", false],
	["kodak_vision3_250d", "Kodak Vision3 250D", false],
	["kodak_vision3_500t", "Kodak Vision3 500T", false],
	["fujifilm_c200", "Fujifilm C200", false],
	["fujifilm_pro_400h", "Fujifilm Pro 400H", false],
	["fujifilm_xtra_400", "Fujifilm Superia X-Tra 400", false],
	["kodak_ektachrome_100", "Kodak Ektachrome 100 (リバーサル)", true],
	["kodak_kodachrome_64", "Kodak Kodachrome 64 (リバーサル)", true],
	["fujifilm_provia_100f", "Fujifilm Provia 100F (リバーサル)", true],
	["fujifilm_velvia_100", "Fujifilm Velvia 100 (リバーサル)", true],
] as const;

const PAPERS = [
	["kodak_portra_endura", "Kodak Portra Endura"],
	["kodak_supra_endura", "Kodak Supra Endura"],
	["kodak_ultra_endura", "Kodak Ultra Endura"],
	["kodak_ektacolor_edge", "Kodak Ektacolor Edge"],
	["fujifilm_crystal_archive_typeii", "Fujifilm Crystal Archive Type II"],
	["kodak_2383", "Kodak 2383 (映画ポジ)"],
	["kodak_2393", "Kodak 2393 (映画ポジ)"],
] as const;

const FORMATS = [
	[35, "35mm"],
	[60, "中判 6×6 (60mm)"],
	[16, "16mm"],
	[8, "8mm"],
] as const;

// 処理解像度はフォーマットから決まる。乳剤内散乱の PSF は µm 単位なので、
// フィルムが通す空間周波数の上限（実測で MTF20% ≈ 105 cycles/mm）を
// Nyquist が上回れば、それ以上の画素は散乱で潰れて意味がない。
// 210 px/mm ≈ 5300dpi。8mm なら 1680px、35mm なら 7350px 相当。
const PX_PER_MM = 210;
// 対話速度の上限。GPU 実測で 2800px≈1.0s、CPU は 1400px≈10s
const MAX_LONG_EDGE = { gpu: 2800, cpu: 1400 };

function targetLongEdge(formatMm: number, gpu: boolean): number {
	return Math.min(formatMm * PX_PER_MM, gpu ? MAX_LONG_EDGE.gpu : MAX_LONG_EDGE.cpu);
}

interface Caps {
	gpu: boolean;
	maxPixels: number; // GPU のバッファ上限から決まる画素数
}

interface WorkerResult {
	id: number;
	ok: boolean;
	w: number;
	h: number;
	rgba: Uint8ClampedArray;
	elapsedMs?: number;
	backend?: string;
	error?: string;
}

const App: React.FC = () => {
	const canvasRef = useRef<HTMLCanvasElement>(null);
	const workerRef = useRef<Worker | null>(null);
	const requestId = useRef(0);
	const pendingParams = useRef<PipelineParams | null>(null);
	const busy = useRef(false);
	const sourceRef = useRef<ImageBitmap | null>(null);

	const [params, setParams] = useState<PipelineParams>(defaultParams);
	const [origData, setOrigData] = useState<ImageData | null>(null);
	const [procData, setProcData] = useState<ImageData | null>(null);
	const [status, setStatus] = useState("画像を選択してください");
	const [downloadUrl, setDownloadUrl] = useState("");

	const onResult = useRef<((r: WorkerResult) => void) | null>(null);
	const [caps] = useState(() => {
		let resolve!: (c: Caps) => void;
		return { promise: new Promise<Caps>((r) => (resolve = r)), resolve };
	});

	useEffect(() => {
		const worker = new Worker(new URL("./film/worker.ts", import.meta.url), {
			type: "module",
		});
		workerRef.current = worker;
		worker.onmessage = (e: MessageEvent<WorkerResult | (Caps & { type: "ready" })>) => {
			if ("type" in e.data && e.data.type === "ready") {
				caps.resolve(e.data);
				setStatus(`${e.data.gpu ? "GPU" : "CPU"} で現像します。画像を選択してください`);
				return;
			}
			onResult.current?.(e.data as WorkerResult);
		};
		return () => worker.terminate();
	}, [caps]);

	// 処理実行（多重実行を避け、最後のパラメータだけ処理）
	const run = (img: ImageData, p: PipelineParams) => {
		const worker = workerRef.current;
		if (!worker) return;
		if (busy.current) {
			pendingParams.current = p;
			return;
		}
		busy.current = true;
		setStatus("現像中…");
		const id = ++requestId.current;
		const rgba = new Uint8ClampedArray(img.data);
		onResult.current = (r) => {
			busy.current = false;
			if (!r.ok) {
				setStatus(`エラー: ${r.error}`);
				return;
			}
			if (r.id === requestId.current) {
				const out = new ImageData(new Uint8ClampedArray(r.rgba), r.w, r.h);
				setProcData(out);
				const canvas = canvasRef.current;
				const ctx = canvas?.getContext("2d");
				if (canvas && ctx) {
					ctx.putImageData(out, 0, 0);
					canvas.toBlob(
						(blob) => blob && setDownloadUrl(URL.createObjectURL(blob)),
						"image/jpeg",
						0.95,
					);
				}
				setStatus(
					`完了 (${(r.backend ?? "cpu").toUpperCase()} ${(r.elapsedMs ?? 0).toFixed(0)}ms, ${r.w}×${r.h})`,
				);
			}
			if (pendingParams.current) {
				const next = pendingParams.current;
				pendingParams.current = null;
				run(img, next);
			}
		};
		worker.postMessage(
			{ id, w: img.width, h: img.height, rgba, params: p },
			[rgba.buffer],
		);
	};

	// パラメータ変更時に再処理（デバウンス）
	useEffect(() => {
		if (!origData) return;
		const t = window.setTimeout(() => run(origData, params), 200);
		return () => clearTimeout(t);
		// eslint-disable-next-line react-hooks/exhaustive-deps
	}, [params, origData]);

	// 押下でオリジナル表示
	useEffect(() => {
		const canvas = canvasRef.current;
		if (!canvas || !origData || !procData) return;
		const ctx = canvas.getContext("2d");
		if (!ctx) return;
		const showOrig = () => ctx.putImageData(origData, 0, 0);
		const showProc = () => ctx.putImageData(procData, 0, 0);
		canvas.addEventListener("pointerdown", showOrig);
		canvas.addEventListener("pointerup", showProc);
		canvas.addEventListener("pointerleave", showProc);
		return () => {
			canvas.removeEventListener("pointerdown", showOrig);
			canvas.removeEventListener("pointerup", showProc);
			canvas.removeEventListener("pointerleave", showProc);
		};
	}, [origData, procData]);

	// 元画像をフォーマットに見合う解像度へ縮小して処理対象にする
	const prepare = useCallback(
		async (img: ImageBitmap, formatMm: number) => {
			const { gpu, maxPixels } = await caps.promise;
			const scale = Math.min(
				1,
				targetLongEdge(formatMm, gpu) / Math.max(img.width, img.height),
				gpu ? Math.sqrt(maxPixels / (img.width * img.height)) : 1,
			);
			const w = Math.round(img.width * scale);
			const h = Math.round(img.height * scale);
			const canvas = canvasRef.current;
			if (!canvas) return;
			canvas.width = w;
			canvas.height = h;
			const off = new OffscreenCanvas(w, h);
			const offCtx = off.getContext("2d");
			if (!offCtx) return;
			offCtx.drawImage(img, 0, 0, w, h);
			const data = offCtx.getImageData(0, 0, w, h);
			setOrigData(data);
			canvas.getContext("2d")?.putImageData(data, 0, 0);
		},
		[caps],
	);

	const onFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
		const file = e.target.files?.[0];
		if (!file) return;
		const img = await createImageBitmap(file);
		sourceRef.current = img;
		await prepare(img, params.filmFormatMm);
	};

	// フォーマットを変えたら必要解像度も変わるので取り直す
	useEffect(() => {
		if (sourceRef.current) prepare(sourceRef.current, params.filmFormatMm);
	}, [params.filmFormatMm, prepare]);

	const set = <K extends keyof PipelineParams>(key: K, value: PipelineParams[K]) =>
		setParams((p) => ({ ...p, [key]: value }));

	const isPositive =
		FILMS.find(([id]) => id === params.filmStock)?.[2] ?? false;

	const slider = (
		label: string,
		value: number,
		min: number,
		max: number,
		step: number,
		onChange: (v: number) => void,
	) => (
		<label style={{ display: "block", marginBottom: 10, fontSize: 13 }}>
			{label}: <b>{value.toFixed(step < 0.1 ? 2 : 1)}</b>
			<input
				type="range"
				min={min}
				max={max}
				step={step}
				value={value}
				onChange={(e) => onChange(Number.parseFloat(e.target.value))}
				style={{ width: "100%" }}
			/>
		</label>
	);

	return (
		<div style={{ maxWidth: 1100, margin: "0 auto", padding: 16, fontFamily: "system-ui, sans-serif" }}>
			<h1 style={{ fontSize: 18 }}>Film Look Simulator — 物理ベース C-41 / RA-4 シミュレーション</h1>
			<div style={{ display: "flex", gap: 24, alignItems: "flex-start", flexWrap: "wrap" }}>
				<div style={{ flex: "0 0 280px" }}>
					<input type="file" accept="image/*" onChange={onFile} style={{ marginBottom: 12 }} />

					<label style={{ display: "block", marginBottom: 8, fontSize: 13 }}>
						フィルム
						<select
							value={params.filmStock}
							onChange={(e) => set("filmStock", e.target.value)}
							style={{ width: "100%" }}
						>
							{FILMS.map(([v, l]) => (
								<option key={v} value={v}>
									{l}
								</option>
							))}
						</select>
					</label>

					{!isPositive && (
						<label style={{ display: "block", marginBottom: 8, fontSize: 13 }}>
							印画紙
							<select
								value={params.paperStock}
								onChange={(e) => set("paperStock", e.target.value)}
								style={{ width: "100%" }}
							>
								{PAPERS.map(([v, l]) => (
									<option key={v} value={v}>{l}</option>
								))}
							</select>
						</label>
					)}

					<label style={{ display: "block", marginBottom: 8, fontSize: 13 }}>
						フォーマット
						<select
							value={params.filmFormatMm}
							onChange={(e) => set("filmFormatMm", Number(e.target.value))}
							style={{ width: "100%" }}
						>
							{FORMATS.map(([v, l]) => (
								<option key={v} value={v}>{l}</option>
							))}
						</select>
					</label>

					<label style={{ display: "block", marginBottom: 8, fontSize: 13 }}>
						<input
							type="checkbox"
							checked={params.autoExposure}
							onChange={(e) => set("autoExposure", e.target.checked)}
						/>{" "}
						自動露出
					</label>

					{slider("露出補正 (EV)", params.exposureEv, -3, 3, 0.1, (v) =>
						set("exposureEv", v),
					)}
					{!isPositive &&
						slider("プリント露光", params.printExposure, 0.25, 4, 0.05, (v) =>
							set("printExposure", v),
						)}
					{!isPositive &&
						slider("Y フィルタ補正", params.yFilterShift, -30, 30, 1, (v) =>
							set("yFilterShift", v),
						)}
					{!isPositive &&
						slider("M フィルタ補正", params.mFilterShift, -30, 30, 1, (v) =>
							set("mFilterShift", v),
						)}
					{slider("ハレーション", params.halation.halationAmount, 0, 4, 0.1, (v) =>
						setParams((p) => ({ ...p, halation: { ...p.halation, halationAmount: v } })),
					)}
					<label style={{ display: "block", marginBottom: 8, fontSize: 13 }}>
						<input
							type="checkbox"
							checked={params.grain.active}
							onChange={(e) =>
								setParams((p) => ({ ...p, grain: { ...p.grain, active: e.target.checked } }))
							}
						/>{" "}
						グレイン
					</label>
					<label style={{ display: "block", marginBottom: 8, fontSize: 13 }}>
						<input
							type="checkbox"
							checked={params.dirCouplers.active}
							onChange={(e) =>
								setParams((p) => ({
									...p,
									dirCouplers: { ...p.dirCouplers, active: e.target.checked },
								}))
							}
						/>{" "}
						DIR カプラー（層間効果）
					</label>

					<p style={{ fontSize: 13, color: "#666" }}>{status}</p>
					{downloadUrl && (
						<a href={downloadUrl} download="filmlook.jpg" style={{ fontSize: 13 }}>
							ダウンロード
						</a>
					)}
				</div>

				<div style={{ flex: "1 1 500px", minWidth: 320 }}>
					<canvas
						ref={canvasRef}
						style={{ width: "100%", background: "#111", display: "block", cursor: "pointer" }}
						title="押している間はオリジナルを表示"
					/>
					<p style={{ fontSize: 12, color: "#888" }}>
						画像を押している間はオリジナルを表示します。
					</p>
				</div>
			</div>
			<p style={{ fontSize: 11, color: "#999", marginTop: 24 }}>
				Film profiles by Andrea Volpato (spektrafilm), CC BY-SA 4.0 —{" "}
				<a href="https://github.com/andreavolpato/spektrafilm">spektrafilm</a>
			</p>
		</div>
	);
};

export default App;
