# IrodoriVoice Studio

マイク入力（非Whisper高精度日本語ASR）→ 高速TTS → 仮想マイク出力を行う Windows 向けリアルタイムボイスチェンジャーアプリです。  
単体 `.exe` として動作し、必要なランタイム・モデルは実行ファイルと同じフォルダに自動ダウンロードされます。

## 主な特徴

- **2つの動作プリセットをワンクリック切替**
  - **★ お薦め（高品質・GPU）**：`Irodori-TTS v5 Small PDD-2step` + `Haas JA v1.5`（48kHz高音質・ゼロショット声クローン対応）
  - **⚡ 超軽量（CPU・VRAM 0MB）**：`simulacra-inc/chibi-tts` + **Google Mecari** / `chibi-yomi` + `chibi-asr`（合計約38〜63MB・VRAM消費0MB・VRChat同時起動向け）
- **リアルタイム低遅延パイプライン**：息継ぎ即発声VAD・句読点分割・先読みTTS生成・途切れのない連続再生
- **Discord風 有効入力ライン＆ノイズ自動調整**
- **GPUモデル明示解放（VRAM 0MB）** & **WAV自動保存（`saved_wav/YYYYMMDD/YYYYMMDD_hhmmss.wav`）**
- **カスタムTTSボイス作成**：Irodoriゼロショット（`.voice.gguf`）および `chibi-tts` カスタム学習（`.gguf`）の両方に対応

## 起動方法（開発環境）

```powershell
pip install -r requirements.txt
python main.py
```

### スタンドアロン EXE のビルド

```powershell
python build_exe.py
```

## 動作要件

- Windows 10 / 11 (x64)
- 仮想マイク出力を使う場合は [VB-CABLE](https://vb-audio.com/Cable/) 等
- 超軽量 `chibi` モードを使用する場合は Node.js v22 以上
- `chibi-tts` カスタムボイスを学習作成する場合は `git` および `uv`
