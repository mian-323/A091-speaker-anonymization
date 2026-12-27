# A091 多语言说话人匿名化复现

**论文**：Probing the Feasibility of Multilingual Speaker Anonymization（Interspeech 2024，Sarina Meyer, Florian Lux, Ngoc Thang Vu）  
**方向**：语音内容保护 · 说话人匿名化  
**复现者**：邓雅心（1120240931）  
**课程**：语音识别与合成课程大作业

本项目复现论文的多语言说话人匿名化推理流水线与评测，包含：

- 英语、德语双语言批量匿名化（330条匿名音频）
- ASV EER 隐私评测（OO / OA / AA 三场景）与 ASR WER 可用性评测
- Gradio Web 交互界面（上传/录音、原音与匿名对比、转录、频谱、韵律、余弦相似度）
- 华为云公网部署记录与开机自启配置

> 说明：模型全部为论文作者和开源项目的**预训练权重**，本项目**不训练、不微调**；代码改动仅为环境兼容与数据准备，不改变论文算法。上游原始README见 [`README_UPSTREAM.md`](README_UPSTREAM.md)。

---

## 界面截图

![英语匿名结果](docs/demo_en.png)

![德语匿名结果](docs/demo_de.png)

---

## 结果速览

### ASV EER（%，越高越匿名，50%≈随机）

| 语言/性别 | OO（原始-原始） | OA（原始注册-匿名测试） | AA（匿名-匿名） |
|---|---|---|---|
| 英语（10人） | 0.00 | 41.67 | 33.10 |
| 德语 女（5人） | 5.00 | 55.00 | 50.31 |
| 德语 男（5人） | 10.00 | 55.63 | 45.00 |

### ASR WER（%，越低内容保留越好）

| 语言 | 原始音频 | 匿名音频 |
|---|---|---|
| 英语 | 2.48 | 6.90 |
| 德语 | 18.60 | 29.73 |

**结论**：

1. 隐私性有效：匿名后OA EER升至42%—56%，ASV接近随机猜测。
2. 可用性保留：WER仅小幅上升，内容仍可理解，体现隐私—可用性权衡。
3. AA低于OA：同一说话人的匿名音频仍可被关联（linkability），是伪身份一致性带来的论文已承认的局限。
4. 跨语言差异：德语VoxPopuli为议会真实语音，口音噪声更复杂，WER整体高于朗读域LibriSpeech。
5. 与论文趋势一致：论文Libri英语WER 2.80%→6.67%，本复现2.48%→6.90%；论文英语匿名EER 34.77%，本复现AA 33.10%。

结果文件：`exp_public_en/`、`exp_public_de/`（`results_summary/.../results.txt`、`asv_pre_ecapa/cosine_out/results.csv`、`asr_pre_whisper/results.csv`）。

---

## 权重下载（重要）

代码仓库不包含模型权重。请从百度网盘下载（约3.4GB，3个压缩包）：

- **百度网盘链接**：`https://pan.baidu.com/s/1l6XcsQu6x6VUmFS-_09R0A?pwd=2fja`
- **提取码**：`2fja`

下载后放到仓库根目录并解压，三个压缩包都会解到 `models/` 下：

```bash
unzip toucan_weights.zip
unzip asv_models.zip
unzip whisper-large-v3.zip
```

解压后目录结构应为：

```
models/
├── embedding_function.pt
├── embedding_gan.pt
├── aligner.pt
├── ToucanTTS_Meta.pt
├── Avocodo.pt
├── embedding_gan_generated_vectors.pt
├── unused_indices_embedding_gan_generated_vectors.pt
├── asv_pre_ecapa/
├── asv_pre_xvector/
└── whisper-large-v3/          # 扁平目录，含 config.json、model.safetensors 等11个文件
```

说明：

- `models/asr_pre`（SpeechBrain ASR评测模型）和 `models/pre_eval_models.zip`（VoicePAT原始包）本复现未使用，无需下载。
- Whisper权重也可用`bash scripts/download_whisper.sh`从ModelScope重新下载（国内网络可用）。
- `embedding_gan_generated_vectors.pt`为5000条预生成伪身份向量，用于余弦阈值0.7的伪身份选择。

---

## 快速开始（助教/评测运行指南）

**环境要求**：Ubuntu 22.04（或WSL2 Ubuntu22.04）、Python 3.10、约10GB磁盘、建议16GB内存；纯CPU即可运行，无需GPU。

### 1. 安装依赖

```bash
bash scripts/setup_env.sh
```

脚本会创建`.venv/`并安装torch2.0.0+cpu、Toucan依赖、Gradio及固定版本的兼容依赖（国内镜像：USTC PyPI、SJTU PyTorch源）。如不在国内网络，可自行替换pip源；Python版本需3.10（torch轮子为cp310）。

### 2. 下载并解压权重

按上面“权重下载”操作，解压后确认`models/whisper-large-v3/config.json`存在。

### 3. 启动Web Demo（最快验证）

```bash
source .venv/bin/activate
python app.py
```

浏览器访问`http://127.0.0.1:7860`。上传`demo_cases/en_case1_spk_908/original.wav`，语言选`en`，点击“开始匿名化”。首次加载模型约30—60秒，单条4—7秒音频CPU处理约10—60秒（视机器而定）。结果区显示原音/匿名音、ASR转录、余弦相似度、频谱与韵律曲线。

### 4. 批量复现与评测（可选，CPU约1—1.5小时/语言）

```bash
source .venv/bin/activate
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

bash run_public.sh       # 英语：80注册+120测试，输出 results_en/
python run_evaluation.py --config eval_pre/eval_pre_public.yaml --lang en --gpu_ids 0

bash run_public_de.sh    # 德语：50注册+80测试，输出 results_de/
python run_evaluation.py --config eval_pre/eval_pre_public.yaml --lang de --gpu_ids 0
```

> 重跑注意：流水线会缓存中间结果。若更改了数据或说话人集合，必须清理旧缓存（`results_*/.../<dataset>_*`与`exp_public_*/asr_pre_whisper`等），否则会出现TTS `KeyError`或ASR评测`ZeroDivisionError`。具体清理命令见文末“常见问题”。

仓库已包含本次实验的最终结果（`exp_public_en/`、`exp_public_de/`），不重跑也可以直接查看。

---

## 数据说明

论文使用CommonVoice 16.1的en/de，但该版本下载入口已下线，可得版本的utterance ID与论文trials重合度为0，无法还原原测试集。本复现改用公开语料，**这是与论文的主要偏差**：

| 语言 | 数据集 | 说话人 | 注册 | 测试 | trials |
|---|---|---|---|---|---|
| 英语 | LibriSpeech test-clean | 10（脚本统一标记为f） | 80 | 120 | 1200 |
| 德语 | VoxPopuli de test | 10（5女5男） | 50 | 80 | 400（f/m各200） |

数据已随仓库提供（`data/`，含音频片段`data/libri_test_clips/`、`data/vox_de_clips/`，约70MB，wav.scp中使用仓库内相对路径），无需重新下载即可运行批量复现。

如需从原始parquet重建数据：

```bash
bash scripts/download_public.sh          # 下载两个parquet到 data/raw/
python scripts/prepare_librispeech.py    # 重新生成 data/libri_test_*
python scripts/prepare_voxpopuli.py      # 重新生成 data/vox-de_test_*
```

论文规模对比：论文覆盖9种语言（en/de/fr/it/es/pt/nl/pl/ru），使用CV16.1+MLS+LibriSpeech+VCTK，CommonVoice每语言男女各10个注册说话人+各5个测试说话人、每人最多70条，每语言trials千到几万级。本复现受10天单人、CPU算力与数据可得性限制，只做en/de、每语言10说话人、共330条匿名音频，结论看趋势。

---

## 方法流程

```
输入语音
  → Whisper large-v3 ASR：识别文本与音素
  → 韵律提取（Aligner + Silero VAD）：音素级 pitch / energy / duration
  → GST说话人嵌入（embedding_function.pt）：64维
  → WGAN伪身份（embedding_gan.pt + 5000候选向量，余弦阈值0.7）：替换说话人嵌入
  → 多语言IMS-Toucan TTS（ToucanTTS_Meta.pt + Avocodo.pt）：16kHz匿名语音
```

评测：ASV EER（ECAPA-TDNN，`asv_pre_ecapa`）三场景OO/OA/AA；ASR WER（Whisper large-v3）。匿名化只替换音色，保留文本与音素级韵律。

---

## 复现所做的工作

### 自己编写的文件

| 文件 | 作用 |
|---|---|
| `app.py` | Gradio Web Demo与推理封装（上传/录音、en/de选择、对比、转录、余弦、频谱、韵律图） |
| `scripts/prepare_librispeech.py` | 英语数据准备：筛选2—15秒、10说话人、80/120划分、trials构造、kaldi格式 |
| `scripts/prepare_voxpopuli.py` | 德语数据准备：5女5男、50/80划分 |
| `scripts/make_demo_cases.py` | 生成4组演示音频并计算余弦，写`demo_cases/index.md` |
| `scripts/setup_env.sh` | 本机/助教环境一键安装 |
| `scripts/download_models.sh`、`scripts/download_whisper.sh`、`scripts/download_public.sh` | 模型与数据下载 |
| `scripts/cloud_setup.sh` | 华为云部署脚本（历史记录） |
| `run_public.sh`、`run_public_de.sh` | 批量匿名化入口 |
| `configs/datasets_public.yaml`、`configs/anon/anon_public.yaml`、`configs/eval_pre/eval_pre_public.yaml` | 自建数据/匿名化/评测配置 |
| `README.md`、`README_UPSTREAM.md` | 复现说明与上游原README |

### 相对上游代码的兼容性修改（不改算法）

| 文件 | 修改 | 原因 |
|---|---|---|
| `anonymization/modules/text/recognition/__init__.py` | espnet相关识别器改为try/except懒加载 | 未装espnet时整包导入失败 |
| `anonymization/modules/text/recognition/whisper.py` | 支持本地目录（含config.json）直接加载 | 离线/受限网络环境 |
| `anonymization/modules/prosody/extraction/ims_prosody_extraction.py` | `torch.set_num_threads`1→8；Silero VAD本地缓存加载，失败回退整段音频 | CPU加速（ASR约2分钟/条→8—10秒/条）；VAD联网卡死 |
| `anonymization/modules/tts/IMSToucan/Preprocessing/AudioPreprocessor.py` | 同上Silero本地加载与回退 | 同上 |
| `configs/anon/anon_public.yaml` | `asr.batch_size: 1` | 避免长音频批处理padding崩溃 |

### 关键工程问题与解决

- GitHub/HuggingFace直连受限：依赖与模型走镜像；Whisper从ModelScope下载并本地加载。
- torch2.0 CPU轮子：SJTU镜像；`torch_complex==0.4.4`、`setuptools==69.5.1`缺失与版本冲突修复。
- Gradio 3.19.1页面报Jinja2错误：固定fastapi0.95.2/starlette0.27.0/pydantic1.10.15/jinja2 3.0.3/markupsafe2.1.5/uvicorn0.21.1/httpx0.24.1。
- Whisper长音频padding崩溃：数据筛选2—15秒 + 推理batch_size=1。
- 旧缓存污染：旧2说话人缓存导致SpeakerExtraction跳过新说话人，TTS报KeyError；ASR评测命中6条旧假设导致ZeroDivisionError；清缓存重跑解决。
- 云端：华为云ECS x1.8u.16g（8vCPU/16GiB/100GB SSD）部署，安全组放行TCP 7860，systemd开机自启；公网HTTP访问。验收后实例与磁盘、EIP已释放，本地运行方式与云端一致。

---

## 演示案例

`demo_cases/index.md`提供4组原音/匿名音频：

| 案例 | 语言 | 余弦相似度（spk-level） | 文本（Whisper识别结果） |
|---|---|---|---|
| en_case1_spk_908 | 英语 | -0.2250 | She ceased and smiled in tears, then sat down in her silver shrine. |
| en_case2_spk_1089 | 英语 | -0.1595 | ... |
| de_case_f_spk_96839 | 德语女 | 0.1866 | die strukturpolitik ist nicht nur wachstumsmotor. |
| de_case_m_spk_124837 | 德语男 | 0.2082 | wir haben immer gesagt handel ist für uns nicht nur eine ökonomische frage. |

Web界面实时计算的是单条音频utt-level余弦，例如英语案例显示0.133、德语男声显示0.336，均远低于阈值0.7。越低越匿名。

---

## 局限

- 数据与论文不同（CV16.1不可得），语料域与规模不一致，结果只能看趋势。
- 规模小（10人/语言、330条匿名音频），统计波动大；英语10说话人统一标记为f，未做真实性别区分；VoxPopuli中部分音频无说话人ID（`spk_None`），计算演示余弦时已排除。
- 同一说话人使用一致伪身份导致AA EER低于OA，存在linkability。
- 纯CPU推理单条约10秒；未评估MP3/AAC/微信二次压缩鲁棒性与主观听感MOS。
- 论文使用的3个ASV模型和3个ASR模型，本复现各使用1个（ECAPA、Whisper large-v3）。

可延伸：二次压缩鲁棒性实验（控制变量、归因、改进验证）、更多语言与更大测试集、伪身份一致性/关联性缓解、GPU加速。

---

## 目录结构

```
.
├── app.py                       # Gradio Web Demo
├── run_anonymization.py         # 上游匿名化入口
├── run_evaluation.py            # 上游评测入口
├── run_public.sh / run_public_de.sh
├── anonymization/               # 上游流水线（含兼容补丁）
├── evaluation/                  # 上游评测框架
├── utils/
├── configs/                     # 上游配置 + 自建 public 配置
├── scripts/                     # 本复现新增脚本
├── data/                        # kaldi格式数据 + 音频片段（已包含）
├── demo_cases/                  # 4组演示音视频与index.md
├── exp_public_en/ exp_public_de/ # 评测结果CSV与summary
├── figures/
├── requirements.txt
├── README.md / README_UPSTREAM.md
└── README_REPRODUCTION.md       # 更详细的复现记录
```

运行时生成：`.venv/`、`results_en/`、`results_de/`。

---

## 常见问题

**Q：没有GPU能跑吗？**  
能。本复现全程在CPU上完成；`run_public.sh`里的`--gpu_ids 0`只是形式参数。

**Q：Gradio页面报Jinja2/Starlette错误？**  
按`scripts/setup_env.sh`固定版本安装：fastapi0.95.2、starlette0.27.0、pydantic1.10.15、jinja2 3.0.3、markupsafe2.1.5、uvicorn0.21.1、httpx0.24.1、gradio3.19.1。

**Q：Silero VAD下载/加载失败？**  
代码已捕获异常并回退为整段音频，不影响运行；如需完整VAD可预下载`snakers4/silero-vad`到`~/.cache/torch/hub/snakers4_silero-vad_master`。

**Q：重跑前要清哪些缓存？**

```bash
rm -rf results_en/transcription/whisper-large-v3/libri_test_* \
       results_en/original_speaker_embeddings/style-embed_2.5_spk-level/libri_test_* \
       results_en/anon_speaker_embeddings/style-embed_2.5_spk-level/libri_test_* \
       results_en/original_prosody/ims_extractor/libri_test_* \
       results_en/anon_speech/ims_sttts_multi/libri_test_* \
       results_en/formatted_data/anon_public_en \
       exp_public_en/asr_pre_whisper
rm -rf results_de/transcription/whisper-large-v3/vox-de_test_* \
       results_de/original_speaker_embeddings/style-embed_2.5_spk-level/vox-de_test_* \
       results_de/anon_speaker_embeddings/style-embed_2.5_spk-level/vox-de_test_* \
       results_de/original_prosody/ims_extractor/vox-de_test_* \
       results_de/anon_speech/ims_sttts_multi/vox-de_test_* \
       results_de/formatted_data/anon_public_de \
       exp_public_de/asr_pre_whisper
```

**Q：模型是你们训练的吗？**  
不是。全部为预训练权重：Whisper large-v3（OpenAI）、GST/WGAN/TTS（论文仓库与IMS-Toucan v2.5）、ASV（VoicePAT）。本复现只做推理、评测与部署，没有训练或微调。

---

## 相关链接

- 论文官方仓库：<https://github.com/DigitalPhonetics/speaker-anonymization>（`multilingual`分支，commit `9463f46`）
- IMS-Toucan v2.5：<https://github.com/DigitalPhonetics/IMS-Toucan/releases/tag/v2.5>
- 论文：<https://doi.org/10.21437/Interspeech.2024-1615>
