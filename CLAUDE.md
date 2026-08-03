# filmlook

物理ベースのフィルムルックシミュレータ。C-41 ネガ → RA-4 プリントを分光レベルでシミュレートする。
アーキテクチャは [spektrafilm](https://github.com/andreavolpato/spektrafilm) 準拠の独自 TypeScript 実装。

## コマンド

```sh
pnpm install
pnpm dev                                   # 開発サーバ
pnpm build                                 # tsc + vite build
pnpm exec tsx scripts/validate.ts ramp     # グレーランプ検証（γカスケード・単調性）
pnpm exec tsx scripts/validate.ts image in.ppm out.ppm [stock]  # PPM 一括処理
pnpm exec tsx scripts/gpu-check.ts         # GPU/CPU 一致・速度（要 pnpm dev）
pnpm exec tsx scripts/gpu-check.ts bench   # 解像度ごとの所要時間
```

## 構成

- `src/film/pipeline.ts` — 全段の統合（CPU 実装 = 数値の基準）。フィルム固有設定もここ
- `src/film/{spectral,curves,couplers,halation,grain,print,scan,gamut}.ts` — 各物理段
- `src/film/gpu/` — WebGPU バックエンド。`backend.ts` = 段の列、`wgsl.ts` = シェーダ、
  `device.ts` = デバイス・バッファ・ディスパッチ
- `src/film/worker.ts` — Web Worker エントリ。GPU 優先、失敗時は CPU。UI は `src/App.tsx` のみ
- `src/film/data/` — プロファイル・光源・CMF・分光 LUT（生成物。手編集しない）
- `scripts/bake-data.py` — spektrafilm リポジトリからデータを焼き出す
- `scripts/reference_*.py` — Python リファレンスとの数値比較

## 検証ワークフロー

パイプラインを変更したら必ず:

1. `scripts/validate.ts ramp` — ミッドグレー ≈0.18、単調性 OK を確認
2. spektrafilm をクローンし `uv run --project <クローン先> python scripts/reference_debug.py <クローン先>`
   と `scripts/debug_midgray.ts` の出力を突き合わせる（ミッドグレー中間値が小数3桁一致すること）
3. `pnpm dev` 起動後 `scripts/gpu-check.ts` — GPU/CPU 差が 1/255 以内、粒状の統計量が一致すること

## ハマりどころ

- プロファイル分光データの null は「測定外 = 光を通さない（透過 0）」。0 濃度にすると
  印画紙の赤感度帯（695nm）が過剰露光されシアン被りする
- リバーサルは DIR 行列が弱くないと「カプラー適用前曲線」の逆算が非単調になり破綻する
  （タイプ別行列は `applyFilmSpecifics` にある）
- 空間効果のカーネルはすべて µm 単位。px 換算は `filmFormatMm × 1000 / max(w, h)`。
  小フォーマットほど px 換算の半径が大きくなるので、処理コストは画素数に比例しない
  （8mm は 35mm の 4 倍以上重い）
- グレインは密度ドメイン・CMY 層別。RGB にノイズを足してはいけない
- GPU は CPU と同じ式・同じ順序を保つ（f32 化による差は 1/255 以内に収まる）。
  乱数系列だけは別なので、粒状は平均と標準偏差で比較する
- σ の大きいぼかしは 1/k に縮小して掛ける（`blurMip`）。箱縮小と双一次拡大のぶんを
  σ' = √(σ²−k²/4)/k で差し引いて合わせる。`MIP_TARGET_SIGMA` を 2 まで下げると破綻するので、
  変えたら必ず `gpu-check.ts` で 1/255 以内を確認すること
- uniform とぼかしカーネルはリングバッファ。`writeBuffer` は submit 前にまとめて実行されるため、
  1 フレーム内で同じ領域を上書きしてはいけない
- バッファ上限（`maxStorageBufferBindingSize`）を超えると WebGPU は例外を投げずに壊れた結果を返す。
  `GpuBackend.maxPixels` で先に弾き、CPU にフォールバックさせる

## データのライセンス

`src/film/data/` は CC BY-SA 4.0（spektrafilm 由来、帰属は README と
`SPEKTRAFILM_LICENSE.txt`）。spektrafilm のコードは GPL 系なので移植（翻訳コピー）は不可。
アルゴリズムを理解して独自実装すること。
