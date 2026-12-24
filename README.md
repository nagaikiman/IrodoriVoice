# IrodoriVoice Studio

マイク入力（非Whisper高精度日本語ASR）→ 高速TTS → 仮想マイク出力を行う Windows 向けリアルタイムボイスチェンジャーアプリです。  
単体 `.exe` として動作し、必要なランタイム・モデルは実行ファイルと同じフォルダに自動ダウンロードされます。

## 主な特徴

- **2つの動作プリセットをワンクリック切替**
  - **★ お薦め（高品質・GPU）**：`Irodori-TTS v5 Small PDD-2step` / `PDD-4step` + `Haas JA v1.5`（48kHz高音質・ゼロショット声クローン対応）
  - **⚡ 超軽量（CPU・VRAM 0MB）**：`simulacra-inc/chibi-tts` + **Google Mecari** / `chibi-yomi` + `chibi-asr`（合計約38〜63MB・VRAM消費0MB・VRChat同時起動向け）
- **リアルタイム低遅延パイプライン**：息継ぎ即発声VAD・句読点分割・先読みTTS生成・途切れのない連続再生
- **Discord風 有効入力ライン＆ノイズ自動調整**
- **GPUモデル明示解放（VRAM 0MB）** & **WAV自動保存（`saved_wav/YYYYMMDD/YYYYMMDD_hhmmss.wav`）**
- **カスタムTTSボイス作成**
  - **Irodori-TTS 用（`.voice.gguf`）**：参照音声から数秒でゼロショット声特徴を作成（`pdd2` / `pdd4` 共通で利用可能）
  - **chibi-tts 用（`.gguf`）**：10〜30秒の参照音声からボタン1つで専用GPU（Vulkan＋CUDA PyTorch・低VRAM自動最適化）によるファインチューニング＆GGUF変換、または既存 `.gguf` のインポートに対応

## 別PCへの引き継ぎ・配布方法

### ソースから開発・ビルドする場合
```powershell
git clone https://github.com/nagaikiman/IrodoriVoice.git
cd IrodoriVoice
pip install -r requirements.txt
python main.py          # 直接起動
python build_exe.py     # 単体 IrodoriVoice.exe をビルド
```

### ビルド済み EXE だけ別PCへ持っていく場合
1. 任意のフォルダに `IrodoriVoice.exe` を配置
2. 作成済みカスタムボイスがあれば以下へコピー（または画面の `+ chibi用TTS作成` → インポートから読み込み）：
   - chibi用：`voices\chibi\<名前>.gguf`
   - Irodori用：`voices\<名前>.voice.gguf`
3. 起動後、使いたいプリセットを選んで「⬇ モデル取得（再取得）」または「▶ リアルタイム変換 開始」を押すと、同じフォルダにランタイム・モデルが自動ダウンロードされます。

## 動作要件

- Windows 10 / 11 (x64)
- 仮想マイク出力を使う場合：[VB-CABLE](https://vb-audio.com/Cable/) などの仮想オーディオデバイス
- 超軽量 `chibi` モードを使用する場合：**Node.js v22 以上**
- `chibi-tts` カスタムボイスを新規学習作成する場合：`git` および `uv`
