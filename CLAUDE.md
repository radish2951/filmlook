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
```

## 構成

- `src/film/pipeline.ts` — 全段の統合。フィルム固有設定（DIR 行列・ハレーションプリセット）もここ
- `src/film/{spectral,curves,couplers,halation,grain,print,scan,gamut}.ts` — 各物理段
- `src/film/worker.ts` — Web Worker エントリ。UI は `src/App.tsx` のみ
- `src/film/data/` — プロファイル・光源・CMF・分光 LUT（生成物。手編集しない）
- `scripts/bake-data.py` — spektrafilm リポジトリからデータを焼き出す
- `scripts/reference_*.py` — Python リファレンスとの数値比較

## 検証ワークフロー

パイプラインを変更したら必ず:

1. `scripts/validate.ts ramp` — ミッドグレー ≈0.18、単調性 OK を確認
2. spektrafilm をクローンし `uv run --project <クローン先> python scripts/reference_debug.py <クローン先>`
   と `scripts/debug_midgray.ts` の出力を突き合わせる（ミッドグレー中間値が小数3桁一致すること）

## ハマりどころ

- プロファイル分光データの null は「測定外 = 光を通さない（透過 0）」。0 濃度にすると
  印画紙の赤感度帯（695nm）が過剰露光されシアン被りする
- リバーサルは DIR 行列が弱くないと「カプラー適用前曲線」の逆算が非単調になり破綻する
  （タイプ別行列は `applyFilmSpecifics` にある）
- 空間効果のカーネルはすべて µm 単位。px 換算は `filmFormatMm × 1000 / max(w, h)`
- グレインは密度ドメイン・CMY 層別。RGB にノイズを足してはいけない

## データのライセンス

`src/film/data/` は CC BY-SA 4.0（spektrafilm 由来、帰属は README と
`SPEKTRAFILM_LICENSE.txt`）。spektrafilm のコードは GPL 系なので移植（翻訳コピー）は不可。
アルゴリズムを理解して独自実装すること。
