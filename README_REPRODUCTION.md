# 复现说明：Probing the Feasibility of Multilingual Speaker Anonymization

本文件记录对 Interspeech 2024 论文 **A091《Probing the Feasibility of Multilingual Speaker Anonymization》** 的复现过程、环境、改动、数据、命令与结果。原始仓库自带的`README.md`保持不动。

- 论文仓库：`DigitalPhonetics/speaker-anonymization`，`multilingual`分支，commit`9463f46`
- 子模块：IMS-Toucan v2.5，commit`5f1dce3ba60a7a8a5550a6327154f46376920c92`
- 复现者：邓雅心（1120240931）
- 复现日期：2026-12-09

---

## 1. 复现范围

复现内容：

- 完整推理链路：Whisper large-v3 ASR → 音素级韵律提取（pitch/energy/duration）→ GST 说话人嵌入 → WGAN 伪身份嵌入 → 多语言 IMS-Toucan TTS
- 隐私评测：ASV EER，OO / OA / AA 三场景
- 可用性评测：ASR WER，原始音频 vs 匿名音频
- Gradio Web demo（本地 + 华为云公网）
- 英语、德语两种语言

未复现内容：

- 论文全量数据（每种语言上百说话人、上千条测试）
- 论文中的其他消融实验（如不同 TTS 后端、不同 ASV 模型组合）

---

## 2. 环境

| 项目 | 配置 |
|---|---|
| 操作系统 | Windows 11 + WSL2 Ubuntu 22.04 |
| Python | 3.10.12（venv：`.venv/`） |
| 计算设备 | 纯 CPU（本地 8 核；云端 8 vCPU） |
| 内存 | 本地 16GB；云端 16GiB |

关键包版本（必须固定，否则会踩兼容性问题）：

```
torch==2.0.0+cpu
torchaudio==2.0.0+cpu
transformers==4.40.2
gradio==3.19.1
fastapi==0.95.2
starlette==0.27.0
pydantic==1.10.15
uvicorn==0.21.1
httpx==0.24.1
jinja2==3.0.3
markupsafe==2.1.5
setuptools==69.5.1
torch_complex==0.4.4
speechbrain==0.5.16
librosa==0.9.2
numpy==1.23.5
```

### 2.1 安装步骤

```bash
git clone --branch multilingual https://github.com/DigitalPhonetics/speaker-anonymization.git
cd speaker-anonymization
git submodule update --init --recursive   # 网络受限时见下方说明

python3 -m venv .venv
source .venv/bin/activate
pip install -U pip setuptools wheel -i https://mirrors.ustc.edu.cn/pypi/simple

# torch 2.0 CPU 轮子
pip install \
  "https://mirrors.sjtug.sjtu.edu.cn/pytorch-wheels/cpu/torch-2.0.0%2Bcpu-cp310-cp310-linux_x86_64.whl" \
  "https://mirrors.sjtug.sjtu.edu.cn/pytorch-wheels/cpu/torchaudio-2.0.0%2Bcpu-cp310-cp310-linux_x86_64.whl" \
  -i https://mirrors.ustc.edu.cn/pypi/simple

# Toucan 依赖（先过滤掉 torch/torchaudio/sounddevice/wandb）
iconv -f UTF-16LE -t UTF-8 anonymization/modules/tts/IMSToucan/requirements.txt \
  | sed 's/\r$//' | sed '1s/^\xEF\xBB\xBF//' \
  | grep -v -E '^(torch|torchaudio|sounddevice|wandb)' > /tmp/toucan-req.txt
pip install -r /tmp/toucan-req.txt -i https://mirrors.ustc.edu.cn/pypi/simple

pip install pandas pyyaml openpyxl seaborn accelerate==0.30.1 noisereduce \
  -i https://mirrors.ustc.edu.cn/pypi/simple
pip install "torch_complex==0.4.4" "setuptools==69.5.1" \
  -i https://mirrors.ustc.edu.cn/pypi/simple
```

完整脚本见`scripts/setup_env.sh`。

### 2.2 网络受限时的处理

- GitHub 直连超时：使用`ghfast.top`/`gh-proxy.com`代理，或对 git 配置`insteadOf`重写
- 子模块 clone 卡住：直接下载 IMS-Toucan v2.5 的 tarball（`ghfast.top`），解压到子模块目录，并核对 commit 为`5f1dce3`
- PyPI 慢：USTC 镜像
- PyTorch 官方源约 20KB/s：SJTUG CPU 轮子镜像（约 11MB/s）
- HuggingFace 不可用：
  - Whisper large-v3 从 ModelScope（`AI-ModelScope/whisper-large-v3`）下载
  - Silero VAD 预下载到`~/.cache/torch/hub/snakers4_silero-vad_master`

---

## 3. 代码改动（相对上游）

所有改动都是为了让 CPU 环境和受限网络下能跑通，不改变算法。

### 3.1 依赖与导入

| 文件 | 改动 | 原因 |
|---|---|---|
| `anonymization/modules/text/recognition/__init__.py` | espnet 相关识别器改为`try/except ImportError`懒加载 | 未装 espnet 时整个包导入失败，导致流水线启动即崩 |
| `anonymization/modules/text/recognition/whisper.py` | 若`model_path`是含`config.json`的本地目录，则直接从本地加载 | 云端 HF 下载卡死；离线环境必须本地加载 |
| `anonymization/modules/prosody/extraction/ims_prosody_extraction.py` | `torch.set_num_threads(1)`→`8` | CPU 推理原来只用 1 线程，ASR 约 2 分钟/条；修改后 8—10 秒/条 |
| 同上 | Silero VAD 从本地缓存`source='local'`加载；加载失败回退整段音频 | `torch.hub.load`联网访问 GitHub 时 SSL 卡死，德语流水线初始化挂起 |
| `anonymization/modules/tts/IMSToucan/Preprocessing/AudioPreprocessor.py` | 同样的 Silero 本地加载与回退 | 同上 |
| `configs/anon/anon_public.yaml` | `asr.batch_size: 1` | 变长长音频批处理触发 Whisper padding 崩溃（3000 vs 3277） |

### 3.2 新增文件

| 文件 | 用途 |
|---|---|
| `app.py` | Gradio demo：上传/录音、语言选择、匿名化、原音/匿名对比、频谱与韵律图、余弦相似度 |
| `configs/datasets_public.yaml` | 指向自建的 LibriSpeech / VoxPopuli 数据 |
| `configs/anon/anon_public.yaml` | 匿名化配置（whisper ASR，batch_size=1） |
| `configs/eval_pre/eval_pre_public.yaml` | 评测配置 |
| `run_public.sh` / `run_public_de.sh` | 英语/德语批量推理入口 |
| `scripts/` | 环境安装、数据准备、模型下载脚本 |

### 3.3 Web demo 前端兼容性

Gradio 3.19.1 在较新的 FastAPI/Starlette 下页面会报`unhashable type: 'dict'`。必须固定：

```
fastapi==0.95.2  starlette==0.27.0  pydantic==1.10.15
uvicorn==0.21.1  httpx==0.24.1  jinja2==3.0.3  markupsafe==2.1.5
```

---

## 4. 模型准备

模型放在`models/`，共约 5.7GB。

```bash
bash scripts/download_models.sh   # Toucan 5 个文件 + VoicePAT pre_eval_models.zip
bash scripts/download_whisper.sh  # ModelScope 下载 Whisper large-v3
```

| 文件 | 说明 |
|---|---|
| `models/embedding_function.pt` | GST 说话人嵌入提取器 |
| `models/embedding_gan.pt` | WGAN 伪身份生成器 |
| `models/aligner.pt` | 音素对齐器 |
| `models/ToucanTTS_Meta.pt` | 多语言 TTS 声学模型 |
| `models/Avocodo.pt` | 声码器 |
| `models/asv_pre_ecapa/`、`models/asv_pre_xvector/`、`models/asr_pre/` | 评测模型（来自`pre_eval_models.zip`） |
| `models/whisper-large-v3/` | ASR，本地扁平目录 |
| `models/embedding_gan_generated_vectors.pt` | 5000 条预生成伪身份向量（余弦阈值 0.7） |

下载 ASV 压缩包时注意校验大小：完整文件为 **1,148,897,880 字节**。镜像经常返回截断文件，用`curl -C -`续传到完整大小后再解压。

---

## 5. 数据准备

论文使用 CommonVoice 16.1 的 en/de。该版本下载入口已下线（页面只提供最新版，旧数据集页也无法访问），且多个可得版本的 utterance ID 与论文 trials 重合度为 0，无法还原原测试集。因此改用公开数据，**这是与论文的主要偏差**：

| 语言 | 数据集 | 说话人 | 注册 | 测试 | trials |
|---|---|---|---|---|---|
| en | LibriSpeech test-clean | 10（脚本标记为 f） | 80 | 120 | 1200 |
| de | VoxPopuli de test | 10（5 女 5 男） | 50 | 80 | 400（f/m 各 200） |

说明：

- 只取 2—15 秒的句子，避开 Whisper 长音频 padding 问题
- 英语只保留`trials_f`；德语同时保留`trials_f`、`trials_m`，评测时按性别分别报告
- kaldi 格式字段：`wav.scp`、`utt2spk`、`spk2utt`、`spk2gender`、`utt2dur`、`text`、`enrolls`、`trials`

复现命令：

```bash
bash scripts/download_public.sh        # 下载两个 parquet
python scripts/prepare_librispeech.py  # 生成 data/libri_test_*
python scripts/prepare_voxpopuli.py    # 生成 data/vox-de_test_*
```

---

## 6. 运行

### 6.1 批量匿名化

```bash
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

bash run_public.sh       # 英语
bash run_public_de.sh    # 德语
```

中间产物在`results_en/`、`results_de/`：

```
results_{lang}/transcription/whisper-large-v3/    ASR 文本
results_{lang}/original_prosody/ims_extractor/   韵律
results_{lang}/original_speaker_embeddings/      原始 GST 嵌入
results_{lang}/anon_speaker_embeddings/          匿名嵌入
results_{lang}/anon_speech/ims_sttts_multi/      匿名 wav
results_{lang}/formatted_data/anon_public_{lang}/ kaldi 评测格式
```

**重跑前务必清理旧缓存**：代码发现缓存存在会跳过说话人提取，说话人集合变化时会漏提取，导致 TTS`KeyError`。例如：

```bash
rm -rf results_en/transcription/whisper-large-v3/libri_test_* \
       results_en/original_speaker_embeddings/style-embed_2.5_spk-level/libri_test_* \
       results_en/anon_speaker_embeddings/style-embed_2.5_spk-level/libri_test_* \
       results_en/original_prosody/ims_extractor/libri_test_* \
       results_en/anon_speech/ims_sttts_multi/libri_test_* \
       results_en/formatted_data/anon_public_en
```

### 6.2 评测

```bash
python run_evaluation.py --config eval_pre/eval_pre_public.yaml --lang en --gpu_ids 0
python run_evaluation.py --config eval_pre/eval_pre_public.yaml --lang de --gpu_ids 0
```

注意`--gpu_ids 0`在纯 CPU 环境下只是形式参数。

结果：

- `exp_public_{lang}/asv_pre_ecapa/cosine_out/results.csv`
- `exp_public_{lang}/asr_pre_whisper/results.csv`
- `exp_public_{lang}/results_summary/.../results.txt`

ASR 评测同样有缓存：`exp_public_*/asr_pre_whisper/<dataset>/text`存在时会直接复用。数据规模变化后必须删除该目录，否则会用旧条数计算，甚至因 ID 不重合触发`ZeroDivisionError`。

### 6.3 Web demo

```bash
source .venv/bin/activate
python app.py
# 浏览器打开 http://localhost:7860
```

功能：上传或录音、选择 en/de、匿名化、原音/匿名音对比、显示 ASR 转录、嵌入余弦相似度、频谱图、韵律曲线。音频自动截断到 15 秒。

---

## 7. 结果

### 7.1 ASV EER（%）

| 语言/性别 | OO（原始-原始） | OA（原始-匿名） | AA（匿名-匿名） |
|---|---|---|---|
| 英语（10 人） | 0.00 | 41.67 | 33.10 |
| 德语 女（5 人） | 5.00 | 55.00 | 50.31 |
| 德语 男（5 人） | 10.00 | 55.63 | 45.00 |

### 7.2 ASR WER（%）

| 语言 | 原始 | 匿名 | 相对上升 |
|---|---|---|---|
| 英语 | 2.48 | 6.90 | +4.42pp |
| 德语 | 18.60 | 29.73 | +11.13pp |

### 7.3 分析

1. **隐私性**：匿名后 OA EER 升至 42%—56%，接近随机猜测，ASV 基本无法再区分说话人，与论文结论一致。
2. **可用性**：WER 仅小幅上升，内容仍可理解，体现隐私—可用性权衡。
3. **AA 低于 OA**：同一说话人的匿名音频仍可被关联（英语 33.10% vs 41.67%），即匿名化对同一说话人使用一致的伪身份。这是论文承认的 linkability 局限，可作为改进方向。
4. **跨语言差异**：德语原始/匿名 WER 都高于英语，VoxPopuli 是真实议会语音，口音和噪声更复杂；LibriSpeech 是朗读语料。

---

## 8. 华为云部署

| 项目 | 配置 |
|---|---|
| 实例 | x1.8u.16g（8 vCPU / 16GiB） |
| 系统 | Ubuntu 22.04 |
| 磁盘 | 100GB SSD |
| 公网 | EIP，5Mbit/s |
| 安全组 | `Sys-WebServer`，入方向放行 TCP 7860 |
| 访问地址 | `http://119.3.229.91:7860`（实例关机后不可用） |

部署步骤见`scripts/cloud_setup.sh`，要点：

1. 安装`ffmpeg`、`sox`、`espeak-ng`、`libsndfile1`、`unzip`、`python3-venv`
2. 按第 2 节建 venv 并装依赖（镜像换成云端可用源）
3. 按第 4 节下载模型；Whisper 用 ModelScope
4. 启动：`nohup .venv/bin/python app.py > app.log 2>&1 &`
5. 本地验证：`curl -sI http://127.0.0.1:7860`

CPU 实例上单条 4 秒音频端到端约 7—8 秒（首次加载模型更久）。按需计费，**不用时关机**；EIP 关机后可能仍计费，验收结束建议释放。

---

## 9. 已知限制

- 数据与论文不同（CV16.1 不可得），规模和域都不一致，数字只能看趋势
- 英语 10 个说话人在脚本中统一标记为 f，实际性别未区分
- 纯 CPU 推理，未测 GPU 性能
- 匿名化对同一说话人保持伪身份一致，导致 AA EER 偏低（linkability）
- 未做论文中的全部消融实验
- 未评估二次压缩（MP3/AAC/微信）下的鲁棒性，列为可选加分实验

---

## 10. 复现耗时

在已解决网络与依赖问题的前提下，单语言全流程（数据准备 + 匿名化 + 评测）在 8 核 CPU 上约 3—4 小时；首次环境搭建与模型下载约 6—8 小时（受网络影响大）。
