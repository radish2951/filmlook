// WebGPU の下回り: デバイス取得、バッファプール、uniform リング、ディスパッチ

import { LAYOUTS, SHADERS } from "./wgsl";

const UNIFORM_SLOT = 256; // uniform の動的オフセット単位
const UNIFORM_SLOTS = 1024;
const KERNEL_RING_BYTES = 4 << 20;
const MAX_GROUPS_X = 65535; // 超えるぶんは y 方向に折り返す

// uniform の内容は全シェーダ共通レイアウト（wgsl.ts の struct U）
export class Uniform {
	readonly f32 = new Float32Array(UNIFORM_SLOT / 4);
	readonly u32 = new Uint32Array(this.f32.buffer);
	reset(w: number, h: number, n: number): this {
		this.f32.fill(0);
		this.u32[0] = w;
		this.u32[1] = h;
		this.u32[2] = n;
		return this;
	}
	misc(x = 0, y = 0, z = 0, w = 0): this {
		this.u32[4] = x;
		this.u32[5] = y;
		this.u32[6] = z;
		this.u32[7] = w;
		return this;
	}
	// p0..p3 は vec4<f32> スロット（i = 0..3）
	vec(i: number, x: number, y = 0, z = 0, w = 0): this {
		this.f32.set([x, y, z, w], 8 + i * 4);
		return this;
	}
	vec3(i: number, v: ArrayLike<number>): this {
		return this.vec(i, v[0], v[1], v[2]);
	}
	// m0..m2 は row-major 3x3
	mat(m: ArrayLike<number>): this {
		for (let r = 0; r < 3; r++) {
			this.f32.set([m[r * 3], m[r * 3 + 1], m[r * 3 + 2], 0], 24 + r * 4);
		}
		return this;
	}
}

export class GpuContext {
	private pipelines = new Map<string, GPUComputePipeline>();
	private layouts = new Map<string, GPUBindGroupLayout>();
	private bindGroups = new Map<string, GPUBindGroup>();
	private uniformBuf: GPUBuffer;
	private uniformStage = new Uint8Array(UNIFORM_SLOT * UNIFORM_SLOTS);
	private uniformCount = 0;
	private kernelBuf: GPUBuffer;
	private kernelOffset = 0;
	private bufferIds = new WeakMap<GPUBuffer, number>();
	private nextBufferId = 1;

	private constructor(readonly device: GPUDevice) {
		this.uniformBuf = device.createBuffer({
			size: UNIFORM_SLOT * UNIFORM_SLOTS,
			usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
		});
		this.kernelBuf = device.createBuffer({
			size: KERNEL_RING_BYTES,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
		});
	}

	static async create(): Promise<GpuContext | null> {
		const gpu = (globalThis.navigator as Navigator | undefined)?.gpu;
		if (!gpu) return null;
		const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
		if (!adapter) return null;
		const device = await adapter.requestDevice();
		device.addEventListener("uncapturederror", (e) => {
			console.error("WebGPU error:", (e as GPUUncapturedErrorEvent).error.message);
		});
		const ctx = new GpuContext(device);
		for (const name of Object.keys(SHADERS)) ctx.pipeline(name);
		return ctx;
	}

	buffer(bytes: number, usage: number): GPUBuffer {
		const buf = this.device.createBuffer({ size: bytes, usage });
		this.bufferIds.set(buf, this.nextBufferId++);
		return buf;
	}

	storage(floats: number): GPUBuffer {
		return this.buffer(
			floats * 4,
			GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
		);
	}

	private layout(sig: string): GPUBindGroupLayout {
		let l = this.layouts.get(sig);
		if (!l) {
			const entries: GPUBindGroupLayoutEntry[] = [
				{
					binding: 0,
					visibility: GPUShaderStage.COMPUTE,
					buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: UNIFORM_SLOT },
				},
			];
			for (let i = 0; i < sig.length; i++) {
				entries.push({
					binding: i + 1,
					visibility: GPUShaderStage.COMPUTE,
					buffer: { type: sig[i] === "r" ? "read-only-storage" : "storage" },
				});
			}
			l = this.device.createBindGroupLayout({ entries });
			this.layouts.set(sig, l);
		}
		return l;
	}

	private pipeline(name: string): GPUComputePipeline {
		let p = this.pipelines.get(name);
		if (!p) {
			p = this.device.createComputePipeline({
				layout: this.device.createPipelineLayout({
					bindGroupLayouts: [this.layout(LAYOUTS[name])],
				}),
				compute: {
					module: this.device.createShaderModule({ code: SHADERS[name], label: name }),
					entryPoint: "main",
				},
				label: name,
			});
			this.pipelines.set(name, p);
		}
		return p;
	}

	private bindGroup(name: string, bufs: GPUBuffer[]): GPUBindGroup {
		const key = `${name}:${bufs.map((b) => this.bufferIds.get(b) ?? 0).join(",")}`;
		let bg = this.bindGroups.get(key);
		if (!bg) {
			bg = this.device.createBindGroup({
				layout: this.layout(LAYOUTS[name]),
				entries: [
					{ binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: UNIFORM_SLOT } },
					...bufs.map((buffer, i) => ({ binding: i + 1, resource: { buffer } })),
				],
			});
			this.bindGroups.set(key, bg);
		}
		return bg;
	}

	clearBindGroups(): void {
		this.bindGroups.clear();
	}

	beginFrame(): void {
		this.uniformCount = 0;
		this.kernelOffset = 0;
	}

	// カーネル等の可変長データをリングに積み、要素インデックスを返す
	pushFloats(data: Float32Array): number {
		const offset = this.kernelOffset;
		const bytes = data.byteLength;
		if (offset + bytes > KERNEL_RING_BYTES) throw new Error("kernel ring overflow");
		this.device.queue.writeBuffer(this.kernelBuf, offset, data);
		this.kernelOffset = (offset + bytes + 255) & ~255;
		return offset / 4;
	}

	get kernels(): GPUBuffer {
		return this.kernelBuf;
	}

	// 1 スレッド 1 要素で count 個ぶんディスパッチする
	dispatch(
		pass: GPUComputePassEncoder,
		name: string,
		bufs: GPUBuffer[],
		u: Uniform,
		count: number,
	): void {
		if (count <= 0) return;
		const groups = Math.ceil(count / 256);
		const gx = Math.min(groups, MAX_GROUPS_X);
		const gy = Math.ceil(groups / gx);
		u.u32[3] = gx * 256;
		if (this.uniformCount >= UNIFORM_SLOTS) throw new Error("uniform ring overflow");
		const slot = this.uniformCount++;
		this.uniformStage.set(new Uint8Array(u.f32.buffer), slot * UNIFORM_SLOT);
		pass.setPipeline(this.pipeline(name));
		pass.setBindGroup(0, this.bindGroup(name, bufs), [slot * UNIFORM_SLOT]);
		pass.dispatchWorkgroups(gx, gy);
	}

	// 記録した uniform をまとめて転送する（submit の直前に呼ぶ）
	flushUniforms(): void {
		this.device.queue.writeBuffer(
			this.uniformBuf,
			0,
			this.uniformStage,
			0,
			this.uniformCount * UNIFORM_SLOT,
		);
	}
}
