# IrodoriVoice Studio — 開発引き継ぎドキュメント（Antigravity / 開発者向け）

このドキュメントは、別 PC の Antigravity（または開発者）が `IrodoriVoice Studio` の開発・デバッグ・機能追加・EXE ビルドを即座に引き継げるようにまとめた設計・運用ガイドです。

- **GitHub リポジトリ**：https://github.com/nagaikiman/IrodoriVoice
- **現在バージョン**：`v1.2.0`
- **対象 OS**：Windows 10 / 11 (x64)
- **基本コンセプト**：単体 `IrodoriVoice.exe`（約 46.8 MB）として配布でき、必要な推論ランタイム・AI モデルは EXE と同じフォルダ配下へ自動ダウンロード（または未導入時のみ自動構築）して動作するリアルタイム音声変換スタジオ。

---

## 1. ディレクトリ・ファイル構成

```text
IrodoriVoice/
├─ main.py                        # アプリ起動エントリポイント (PySide6 + DARK STUDIO QSS)
├─ build_exe.py                   # PyInstaller --onefile ビルドスクリプト (torch/scipy除外で約47MB維持)
├─ requirements.txt               # GUI本体用の最小依存 (PySide6, sounddevice, numpy, pyinstaller)
├─ README.md                      # ユーザー向け説明書・スクショ・権利＆免責事項
├─ HANDOFF.md                     # 本引き継ぎドキュメント
├─ app/
│  ├─ constants.py                # 定数・パス解決・プリセット・Irodori/chibi/ASRモデル定義・Mecari定義
│  ├─ config.py                   # config.json 読み込み・保存管理 (devices / models / tts / vad / vc)
│  ├─ styles.py                   # 軽量スタジオダーク QSS (CPU/GPU負荷ゼロ・タブ対応)
│  ├─ audio_devices.py            # WASAPI専用デバイス列挙・OS既定自動追従・USB抜き差し再スキャン
│  ├─ audio_io.py                 # 16kHz WASAPIマイク入力 & 途切れゼロ連続再生 OutputStream (仮想/モニター独立音量)
│  ├─ input_meter.py              # Discord風 有効入力ライン (dB) ドラッグ指定メーター
│  ├─ model_manager.py            # speech.cpp / chibi-runtime / Google Mecari モデルDL＆ボイス管理
│  ├─ pipeline.py                 # Tab 1: VAD -> ASR HTTP -> 句読点分割 -> TTS HTTP -> 連続再生パイプライン
│  ├─ chibi_server_template.py    # runtime/chibi/chibi_server.mjs のEXE同梱テンプレート (変更時は要同期!)
│  ├─ chibi_trainer.py            # chibi-tts カスタムボイス学習 (add-voice + GGUF変換・GPU最適化内蔵)
│  ├─ vc_constants.py             # Tab 2: RVC v2 / Seed-VC / Beatrice v2 定数・モデル自動探索
│  ├─ vc_pipeline.py              # Tab 2: VC HTTPクライアント・自動環境構築 (二重導入防止)・ストリーミングVC
│  ├─ vc_server_template.py       # runtime/vc/vc_server.py のEXE同梱テンプレート (変更時は要同期!)
│  ├─ vc_tab.py                   # Tab 2: リアルタイム VC / RVC UI パネル (3エンジン切替)
│  └─ main_window.py              # メインウィンドウ (共通オーディオ部 + 2タブ統合 + GPU排他制御)
├─ docs/
│  ├─ screenshot.png              # Tab 1 スクリーンショット
│  ├─ screenshot_vc_tab.png       # Tab 2 スクリーンショット
│  ├─ build_presentation.py       # 勉強会用 PowerPoint (5枚) 自動生成スクリプト
│  └─ IrodoriVoice_StudySession.pptx  # 勉強会用スライド (ローカル生成)
└─ (以下は実行時に EXE と同フォルダへ自動生成・.gitignore 対象)
   ├─ runtime/
   │  ├─ speech.exe (+ Vulkan DLLs)   # speech.cpp v0.20.0
   │  ├─ chibi/chibi_server.mjs       # Node.js WASM 推論サーバー (chibi-runtime + chibi-runtime-mecari)
   │  └─ vc/vc_server.py              # Python VC 推論サーバー (RVC v2 / Seed-VC / Beatrice v2)
   ├─ data/
   │  ├─ speech.cpp/models/           # Irodori-TTS / Haas / Parakeet / Silero VAD
   │  └─ chibi/                       # chibi-tts / chibi-yomi / chibi-asr / mecari-web/models/*.bin.xz
   ├─ voices/
   │  ├─ *.voice.gguf                 # Irodori-TTS ゼロショット声特徴 (約41KB・数秒作成・pdd2/pdd4共通)
   │  ├─ chibi/*.gguf                 # chibi-tts 学習済みカスタムモデル (約3MB・CPU/VRAM 0MB)
   │  └─ rvc/*.pth, *.index           # RVC v2 モデル配置先 (親フォルダの ../RVC/ も自動スキャン)
   ├─ tools/                          # chibi-tts 学習リポジトリ / Seed-VC リポジトリ / 自動作成 .venv
   └─ saved_wav/YYYYMMDD/             # WAV自動保存先 (YYYYMMDD_hhmmss.wav)
```

---

## 2. アーキテクチャ & 推論エンジン設計

### なぜ「外部ローカル HTTP サーバー分離」構成にしているか
- `IrodoriVoice.exe` 本体は **PySide6 + numpy + sounddevice のみ（46.8 MB）** に保ち、重い推論エンジンはすべて外部サブプロセス（ローカル HTTP サーバー）として起動します。
- サーバー側スクリプト（`chibi_server.mjs` / `vc_server.py`）は `app/chibi_server_template.py` と `app/vc_server_template.py` に文字列として埋め込んでおり、EXE 単体で別 PC へ持っていっても実行時に自動で `runtime/` 配下へ書き出されます。
- **重要**：`runtime/chibi/chibi_server.mjs` または `runtime/vc/vc_server.py` を編集した場合は、**必ず対応する `*_template.py` を再生成してから `build_exe.py` を実行すること**。

### Tab 1：ASR → TTS 変換（2大プリセット）
1. **★ お薦め（高品質・GPU）**
   - **ランタイム**：`speech.cpp v0.20.0` Windows Vulkan 版（`runtime/speech.exe serve`）
   - **ASR**：`haas-ja-v1.5`（既定・実測 53ms）ほか `parakeet-tdt_ctc-0.6b-ja-dialogue`（43ms）、`nemotron-3.5-asr-streaming-0.6b-ja-dialogue`、`cohere-transcribe-2.0-nano`、`qwen3-asr` 等
   - **TTS**：`irodori-tts-v5-pdd2`（2step・最速約200ms）および `irodori-tts-v5-pdd4`（4step・高自然さ UTMOS 3.642・約240ms）、蒸留デコーダ `w384-48k`
   - **低遅延の工夫**：
     - `SpeechSegmenter`：無音確定 220ms、ソフト上限 2.2s（90ms微小ポーズで切出し）、ハード上限 3.5s
     - `_split_for_low_latency()`：句読点で先出し分割し、1フレーズ目再生中に次フレーズを並列先読み生成
     - `_gpu_keepalive_loop()`：ノートPC GPU の省電力 P8 落ち（7秒無音で 1.5〜2秒スパイク）を防ぐため、7秒無操作時に 0.1s 無音 ASR を送信
2. **⚡ 超軽量（CPU・VRAM 0MB — VRChat 同時起動向け）**
   - **ランタイム**：Node.js v22+ 上の `chibi_server.mjs`（`chibi-runtime` + `chibi-runtime-mecari`）
   - **モデル**：`chibi-tts:int4/int8`（3〜5MB）+ `chibi-asr:int8/int4`（18〜30MB）
   - **読み推定エンジン（選択可）**：
     - **Google Mecari**（既定・25MB・`data/chibi/mecari-web/models/mecari_prons_pitch.bin.xz` を `file://` URL 指定で完全オフラインロード・実測 181〜219ms / RTFx 21〜37x）
     - **chibi-yomi**（6.8MB・辞書レスニューラル・実測 145ms）
   - **chibi カスタムボイス学習（`app/chibi_trainer.py`）**：
     - 10〜30秒の参照音声から `simulacra-inc/chibi-tts add-voice`（Irodori 教師700文生成＋4.5Mモデル再学習）→ `convert.py` で `.gguf` 化
     - **内蔵済み Windows NVIDIA GPU 最適化（絶対に消さないこと）**：
       1. `GGML_VK_VISIBLE_DEVICES` を専用 GPU インデックスへ自動設定（オンボード Intel Arc 回避）
       2. `uv sync --extra data` 後に `nvidia-smi` があれば CUDA 版 PyTorch（`cu128`）を自動導入し、実行時は `uv run --no-sync` を使用（`uv` による CPU 版への書き戻し防止）
       3. VRAM 10GB 未満の GPU では `dataset.py` に `micro_batch_frames=2250` を自動パッチ（6GB VRAM での PCIe スラッシング回避・約 8 倍高速化）
       4. 中断された未完了の `work/<name>/run/` を自動クリアして再開可能

### Tab 2：リアルタイム VC / RVC（3エンジン切替）
- **サーバー**：`runtime/vc/vc_server.py`（`/v1/vc/load`, `/v1/vc/params`, `/v1/vc/convert`, `/v1/vc/unload`）
- **1. RVC v2 (`rvc_v2`)**：`rvc-python`（CUDA / CPU）、`.pth`＋同フォルダ `.index` 自動ペアリング、実測 243ms/1sチャンク（RTX 1000 Ada）
- **3. Seed-VC (`seed_vc`)**：`Plachtaa/seed-vc` を `tools/vc/seed-vc` へ自動クローン、参照 WAV 1本のみでゼロショット変換
- **4. Beatrice v2 (`beatrice_v2`)**：**ライセンス遵守のため `beatrice.lib` は同梱せず**、ユーザーが公式（https://prj-beatrice.com/ ）から導入した `.vst3` を `pedalboard` で直接ホスト（CPU / VRAM 0MB）
- **二重インストール防止ガード**：
  - `is_rvc_ready()` / `is_seed_vc_ready()` / `is_pedalboard_ready()` で既存 Python 環境を検査し、導入済みならセットアップボタンを無効化し内部でも `import` チェック後にスキップする。
  - 開始ボタン押下時に未導入だった場合のみ不足分を自動導入する。
- **排他制御**：Tab 1 と Tab 2 は共通の `AudioOutputPlayer` を使い、片方を開始すると他方の GPU モデルとマイクを自動解放する。

---

## 3. 絶対に壊してはいけない UI / 品質ルール（過去の修正履歴）

1. **840px 幅で右端見切れゼロ（必須テスト項目）**
   - すべての `QComboBox` は `AdjustToMinimumContentsLengthWithIcon`、`setMinimumContentsLength(10)`、`Expanding`、`view().setMinimumWidth(460)` を設定すること。
   - UI 変更後は必ず 840px 幅で `scroll.widget().width() <= scroll.viewport().width()` を確認すること。
2. **マウスホイールによる誤操作完全ブロック**
   - すべての `QComboBox` と `QSlider` は `NoWheelComboBox` / `NoWheelSlider`（`wheelEvent` で `event.ignore()`）を使うこと。スクロール中にコンボボックスやスライダーの値が勝手に変わるバグは厳禁。
3. **仮想マイク音量とモニター音量の完全独立（1%〜200%）**
   - `devices.output_gain`（仮想マイク）と `devices.monitor_gain`（モニター）は別スライダー・別パラメータで扱い、最低値は **1%** を維持すること。
4. **WASAPI 専用デバイス列挙 & USB 抜き差し対応**
   - MME / WDM-KS の重複デバイスを出さず WASAPI のみ表示。「🔄 デバイス再スキャン」時は `sd._terminate(); sd._initialize()` で PortAudio を再初期化すること。
   - 初期化中は `self._initializing = True` ガードを張り、コンボ初期化シグナルでユーザー設定（`monitor_enabled` 等）を上書きしないこと。
5. **PyInstaller EXE ビルド時の上書き保護**
   - ユーザーが `IrodoriVoice.exe` を開いたままビルドしても失敗しないよう、`build_exe.py` は既存 EXE を `IrodoriVoice_prev.exe` へリネームしてからコピーする仕組みを維持すること。

---

## 4. 別 PC での開発セットアップ & 検証コマンド

### 初回セットアップ（PowerShell）
```powershell
git clone https://github.com/nagaikiman/IrodoriVoice.git
cd IrodoriVoice
pip install -r requirements.txt
python main.py
```

### サーバーコード変更時のテンプレート同期
```powershell
# runtime/chibi/chibi_server.mjs を変更した場合
python -c "from pathlib import Path; s=Path('runtime/chibi/chibi_server.mjs').read_text('utf-8'); Path('app/chibi_server_template.py').write_text(f'CHIBI_SERVER_MJS = {s!r}\n', 'utf-8')"

# runtime/vc/vc_server.py を変更した場合
python -c "from pathlib import Path; s=Path('runtime/vc/vc_server.py').read_text('utf-8'); Path('app/vc_server_template.py').write_text(f'VC_SERVER_PY = {s!r}\n', 'utf-8')"
```

### UI 見切れゼロ自動検証（840px 幅・全タブ＆全エンジン）
```powershell
@'
import sys
from PySide6.QtWidgets import QApplication, QScrollArea
from app.main_window import MainWindow
import app.styles as styles

app = QApplication(sys.argv)
app.setStyleSheet(styles.STYLESHEET)
w = MainWindow()
w.resize(840, 740)
w.show()
app.processEvents()
scroll = w.findChild(QScrollArea)
assert scroll.widget().width() <= scroll.viewport().width(), "Tab 1 overflow!"
w._tabs.setCurrentIndex(1)
for eng in ("rvc_v2", "seed_vc", "beatrice_v2"):
    w._vc_tab._cmb_engine.setCurrentIndex(w._vc_tab._cmb_engine.findData(eng))
    app.processEvents()
    assert scroll.widget().width() <= scroll.viewport().width(), f"Tab 2 {eng} overflow!"
w.close()
print("ALL UI CHECKS PASSED!")
'@ | python -
```

### スタンドアロン EXE ビルド
```powershell
python build_exe.py
# 出力: IrodoriVoice.exe (約 46.8 MB)
```

---

## 5. 今後の開発・改善候補（別 PC でのタスク引き継ぎメモ）

1. **Seed-VC リアルタイム変換の実機チューニング**
   - `runtime/vc/vc_server.py` の `SeedVCEngine` は現在 `SeedVCWrapper.convert_voice()` 経由でチャンク変換している。さらなる低遅延化（プロンプト特徴量の事前キャッシュ・`real-time-gui.py` 相当の SOLA ストリーミング化）を行うとより滑らかになる。
2. **Beatrice v2 VST3 実機動作確認 & パラメータマッピング拡充**
   - 公式 `.vst3` を導入した環境で `self._plugin.parameters.keys()` の実名を確認し、Pitch / Formant / Speaker ID / Average Source Pitch 等のスライダー対応を精密化する。
3. **RVC v2 インメモリ推論化（さらなる低遅延化）**
   - 現在 `RVCv2Engine.convert()` は `rvc_python.infer_file()`（一時 WAV 経由、実測 243ms）を使用している。内部の `vc_single` 等へ直接 numpy 配列を渡す形に最適化すれば、ディスク I/O を省いてさらに数十 ms 短縮可能。
4. **Irodori-TTS による RVC 学習用データセット一括生成機能**
   - Irodori の声から RVC 学習用の大量 WAV をアプリ内で自動生成する機能（必要に応じてタブ3またはボイス作成メニューへ追加）。
5. **Pixel 6a (Termux) / Raspberry Pi 5 向けリモート `chibi` 母艦サーバー化**
   - `runtime/chibi/chibi_server.mjs` に `chibi-llm` エンドポイントを追加し、M5Stack CoreS3 スタックチャンからローカル HTTP で完全オフライン会話する拡張。

---

## 6. ユーザー運用ルール（Antigravity 向けリマインダー）
- やり取りと回答は **日本語** で行うこと。
- 成果物・作成/更新したファイルやフォルダを案内するときは、一覧だけでなく本文中の言及も含め **必ずフルパスをコードスパンで記載** すること（短縮リンクやファイル名のみ表記は不可）。
- ファイルや EXE などの成果物を書き出したら、最後に必ずサンドボックス外で `Start-Process explorer.exe -ArgumentList '/select,"<代表ファイルのフルパス>"'` を実行して Windows エクスプローラーを開くこと。
