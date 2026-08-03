# filmlook

物理ベースのフィルムルックシミュレータ。カラーネガ（C-41）→ 光学プリント（RA-4）の光学・化学過程を分光レベルでシミュレートし、ブラウザ上で動作する。

## パイプライン

```
sRGB 入力 → リニア化 → 自動露出
 → 分光露光（スペクトルアップサンプリング × フィルム分光感度、2D LUT）
 → 乳剤内散乱・ハレーション（µm 単位、フォーマット依存）
 → 特性曲線 + DIR カプラー（層間効果・隣接効果）
 → 粒状（Poisson–binomial 粒子モデル、密度ドメイン・層別）
 → ネガ分光濃度（色素 + オレンジマスク）→ Beer–Lambert
 → 引き伸ばし露光（ダイクロイック Y/M フィルター、実測分光）
 → 印画紙現像（特性曲線） → 観察光源下で XYZ 積分 → sRGB 出力
```

リバーサル（Ektachrome）はプリントを経ずスライドを直接スキャンする。

主な物理挙動は曲線とデータから創発する: ハイライトの滑らかな脱色（shoulder の差）、
彩度と低コントラストの両立（DIR 層間抑制）、エッジの隣接効果（MTF>100%）、
中間調で最大になる粒状、フォーマットに比例する粒状量、赤偏重のハレーション。

## 実装

- `src/film/` — 処理コア（依存なしの TypeScript、Web Worker で実行）
- `src/film/data/` — フィルム・印画紙プロファイル、光源、CMF、分光 LUT
- `scripts/bake-data.py` — spektrafilm リポジトリからデータを焼き出す
- `scripts/validate.ts` — グレーランプ検証・PPM 一括処理
- `scripts/reference_*.py` — spektrafilm（Python）とのリファレンス比較

アーキテクチャは [spektrafilm](https://github.com/andreavolpato/spektrafilm)
（旧 agx-emulsion）に準拠した独自実装。グレーランプ・カラーチャート・実写で
リファレンス出力との一致を検証済み（ニュートラル・肌トーンで差 ≤0.6%）。

## 実行

```sh
npm install
npm run dev
```

検証:

```sh
npx tsx scripts/validate.ts ramp                     # γカスケード検証
npx tsx scripts/validate.ts image in.ppm out.ppm     # PPM 処理
```

## データのライセンスと帰属

`src/film/data/` のフィルムプロファイルと分光 LUT は
Andrea Volpato 氏の [spektrafilm](https://github.com/andreavolpato/spektrafilm) 由来
（CC BY-SA 4.0、詳細は `src/film/data/SPEKTRAFILM_LICENSE.txt`）。
これらのデータおよびその派生物は CC BY-SA 4.0 を継承する。
処理コードは spektrafilm のアルゴリズムを参考にした独自実装。
