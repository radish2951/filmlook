// GPU バックエンドと CPU 実装の一致・速度をブラウザで検証する
// 実行: pnpm dev を起動した状態で `pnpm exec tsx scripts/gpu-check.ts [bench] [origin]`
//       bench を付けると解像度ごとの所要時間だけを測る

import { deflateSync } from "node:zlib";
import { chromium } from "playwright-core";

const args = process.argv.slice(2);
const benchMode = args[0] === "bench";
const origin = args[benchMode ? 1 : 0] ?? "http://localhost:5173";
const url = `${origin}/scripts/gpu-check.html`;

// アプリのスモークテスト用に PNG を組み立てる
function makePng(w: number, h: number): Buffer {
	const raw = Buffer.alloc(h * (w * 3 + 1));
	for (let y = 0; y < h; y++) {
		const row = y * (w * 3 + 1);
		for (let x = 0; x < w; x++) {
			raw[row + 1 + x * 3] = (x * 255) / w;
			raw[row + 2 + x * 3] = (y * 255) / h;
			raw[row + 3 + x * 3] = ((x ^ y) & 0xff);
		}
	}
	const chunk = (type: string, data: Buffer) => {
		const len = Buffer.alloc(4);
		len.writeUInt32BE(data.length);
		const body = Buffer.concat([Buffer.from(type, "ascii"), data]);
		const crc = Buffer.alloc(4);
		crc.writeUInt32BE(crc32(body));
		return Buffer.concat([len, body, crc]);
	};
	const ihdr = Buffer.alloc(13);
	ihdr.writeUInt32BE(w, 0);
	ihdr.writeUInt32BE(h, 4);
	ihdr[8] = 8; // bit depth
	ihdr[9] = 2; // truecolor
	return Buffer.concat([
		Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
		chunk("IHDR", ihdr),
		chunk("IDAT", deflateSync(raw)),
		chunk("IEND", Buffer.alloc(0)),
	]);
}

function crc32(buf: Buffer): number {
	let c = ~0;
	for (const byte of buf) {
		c ^= byte;
		for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
	}
	return ~c >>> 0;
}

const browser = await chromium.launch({
	channel: "chrome",
	args: ["--enable-unsafe-webgpu", "--use-angle=metal"],
});
const page = await browser.newPage();
page.on("console", (m) => console.log(`[browser] ${m.text()}`));
page.on("pageerror", (e) => console.error(`[browser error] ${e.message}`));
await page.goto(url, { waitUntil: "load" });

if (benchMode) {
	const sizes = [
		[1400, 933],
		[2000, 1333],
		[2400, 1600],
		[2800, 1867],
		[3200, 2133],
		[4000, 2667],
		[5000, 3333],
	];
	const bench = await page.evaluate(
		(s) => (window as unknown as { bench: (x: number[][]) => Promise<unknown> }).bench(s),
		sizes,
		{ timeout: 900_000 },
	);
	console.log(JSON.stringify(bench, null, 1));
	await browser.close();
	process.exit(0);
}

const out = await page.evaluate(
	() => (window as unknown as { runCheck: () => Promise<unknown> }).runCheck(),
	null,
	{ timeout: 600_000 },
);
console.log(JSON.stringify(out, null, 2));

await page.evaluate(
	() => (window as unknown as { renderCompare: () => Promise<boolean> }).renderCompare(),
	null,
	{ timeout: 600_000 },
);
await page.locator("#view").screenshot({ path: "/tmp/gpu-compare.png" });
console.log("目視用の比較画像: /tmp/gpu-compare.png（左 CPU / 右 GPU）");

// アプリ本体（Web Worker 経由）のスモークテスト
const app = await browser.newPage();
app.on("pageerror", (e) => console.error(`[app error] ${e.message}`));
await app.goto(origin, { waitUntil: "load" });
await app.setInputFiles('input[type="file"]', {
	name: "test.png",
	mimeType: "image/png",
	buffer: makePng(4000, 2667),
});
await app.waitForFunction(() => document.body.innerText.includes("完了"), null, {
	timeout: 120_000,
});
// フォーマットごとに処理解像度が変わることを確認する
const readStatus = () =>
	app.evaluate(() => document.body.innerText.match(/完了 \(.*?\)/)?.[0] ?? "");
console.log(`アプリ（Worker 経由、4000x2667 を投入）: 35mm → ${await readStatus()}`);

const formatSelect = app.locator('label:has-text("フォーマット") select');
for (const [value, label] of [
	["8", "8mm"],
	["16", "16mm"],
	["60", "6x6"],
]) {
	await formatSelect.selectOption(value);
	await app
		.waitForFunction(() => document.body.innerText.includes("現像中"), null, { timeout: 10_000 })
		.catch(() => {});
	await app.waitForFunction(() => document.body.innerText.includes("完了"), null, {
		timeout: 120_000,
	});
	console.log(`  ${label} → ${await readStatus()}`);
}
await app.locator("canvas").screenshot({ path: "/tmp/gpu-app.png" });
await browser.close();
