# Cohere Transcribe 2 TensorRT Python SDK

## 1. 目的

Cohere Transcribe 2およびTranscribe 2 Nanoを、NVIDIA TensorRTを使用して高速にローカル推論するPython SDKを開発してください。

公式Cohere Python SDKとのインターフェース互換性を維持し、PyPIから配布可能なパッケージとして完成させてください。

## 2. 参考リポジトリ

- 公式SDK：https://github.com/cohere-ai/cohere-python
- Transcribe 2：https://huggingface.co/CohereLabs/cohere-transcribe-2.0
- Transcribe 2 Nano：https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano
- Transformers：https://github.com/huggingface/transformers
- TensorRT：https://github.com/NVIDIA/TensorRT
- FLEURS：https://huggingface.co/datasets/google/fleurs

## 3. SDKの実装

最初に公式Cohere Python SDKのリポジトリをクローンし、Transcribe 2およびTranscribe 2 Nanoに関係しないコード、依存関係、テスト、ドキュメントを削除してください。

公式SDKのAPI呼び出し部分をTensorRTによるローカル推論に置き換えてください。SDKをゼロから再実装するのではなく、既存のコードを最大限再利用してください。

- 公式SDKのクラス、メソッド、引数、戻り値、型定義を維持する。
- APIキーおよび外部推論APIを不要とする。
- 両モデルの切り替えはmodel引数で行う。
- 公式SDKの音声認識機能を可能な限り維持する。
- バッチ推論用のAPIを追加する。

## 4. TensorRT Backend

NVIDIA CUDA環境のみを対象としてください。CPU、MPS、ROCmによるモデル推論への対応は不要です。

公式Transformers実装とモデルアーキテクチャを調査した上で、encoderとdecoderの両方をTensorRTで実装してください。

CUDA Graphs、CUDA streams、operator fusion, triton, カーネル最適化などの最適化についても検討し、実測に基づいて採用してください。

モデルの推論処理をPyTorchやTransformersにフォールバックさせることは禁止します。モデル変換、前処理、後処理、テンソル管理への利用は許容します。

両モデルで共通化できる処理は共通化し、モデル固有のパラメータは公式configから取得してください。

## 5. ベンチマーク

Google FLEURSを使用し、両モデルが対応する全言語のtest split全体で評価してください。対応言語およびFLEURSのsubset名は公式情報から確認してください。

### 比較対象

| Model | Backend |
|---|---|
| Transcribe 2 | Transformers |
| Transcribe 2 | TensorRT |
| Transcribe 2 Nano | Transformers |
| Transcribe 2 Nano | TensorRT |

### 評価条件

- Batch size: 16
- Precision: FP16
- Device: CUDA
- Decoding: Greedy decoding
- Temperature: 0
- Dataset split: Test

すべての比較対象で、モデルウェイト、音声前処理、デコーディング設定、テキスト正規化、サンプル順序を統一してください。

ベースラインには公式Hugging Face Transformers実装を使用してください。

### 評価指標

- Character Error Rate (CER)
- 言語別CER
- Total inference time
- Real-Time Factor (RTF)

事前にwarm-upを実施し、CUDA synchronizationを使用して正確に計測してください。モデルのダウンロード、engine build、モデルロード、データセットの読み込み時間は定常推論時間から除外してください。

### 結果

モデルごとに以下の形式の比較表を生成してください。

| Language | Transformers CER | TensorRT CER | Transformers Time | TensorRT Time | Speedup |
|---|---:|---:|---:|---:|---:|

全対応言語および全体の集計結果を含め、CSV形式で保存してください。

Transformersと同等の認識精度を維持しながら、可能な限り推論速度を向上させてください。

## 6. パッケージ構成

PyPIから配布可能なPythonパッケージとして構成してください。

パッケージ名は仮に `cohere-transcribe-trt` とします。

```text
cohere-transcribe-trt/
├── src/
│   └── cohere/
│       ├── audio/
│       ├── backend/
│       └── ...
├── benchmarks/
├── tests/
├── examples/
├── pyproject.toml
├── AGENTS.md
├── .gitignore
├── README.md
...
```

公式SDKの既存構成を尊重し、必要に応じて調整してください。

- `pyproject.toml`による依存関係管理
- Wheelおよびsource distributionの生成
- 開発用・ベンチマーク用依存関係の分離
- 公式SDKとのimport互換性
- モデルウェイトやTensorRT engineをパッケージに含めない

実際のPyPIへの公開は不要です。

## 7. テストとドキュメント

pytestを使用し、API互換性、両モデルの推論、バッチ推論、可変長音声、エンジンキャッシュ、オフライン推論、Transformersとの精度比較を検証してください。

README.mdは英語で記述し、インストール方法、システム要件、使用例、対応モデル、ベンチマーク結果、制限事項を記載してください。

## 8. 開発方針

- 公式SDKおよびモデルのソースコードを確認してから実装すること。
- 不要な抽象化や過剰な設計を避けること。
- 精度を犠牲にした高速化を行わないこと。
- 未実装の機能やplaceholderを残さないこと。
- 設計や実装計画の提示だけで終了せず、実装、最適化、テスト、ベンチマーク、パッケージングまで完了すること。