import gc
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import gradio as gr
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

from utils import parse_yaml
from anonymization.pipelines.sttts_pipeline import STTTSPipeline

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "configs" / "anon" / "anon_public.yaml"
MAX_SECONDS = 15


def read_transcript(lang, utt="utt1"):
    path = ROOT / f"results_{lang}" / "transcription" / "whisper-large-v3" / "demo" / "text"
    if not path.exists():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(utt + " "):
            return line.split(" ", 1)[1].strip("~# ")
    return ""


def load_prosody(lang, name):
    path = ROOT / f"results_{lang}" / "original_prosody" / "ims_extractor" / "demo" / f"{name}.pt"
    if not path.exists():
        return None
    data = torch.load(path, map_location="cpu")
    if isinstance(data, list) and data:
        data = data[0]
    return np.asarray(data).reshape(-1)


def plot_spectrograms(original_path, anonymized_path):
    y1, sr1 = librosa.load(original_path, sr=16000, mono=True)
    y2, sr2 = librosa.load(anonymized_path, sr=16000, mono=True)
    fig, axes = plt.subplots(2, 1, figsize=(7, 4), constrained_layout=True)
    for ax, y, title in zip(axes, [y1, y2], ["Original", "Anonymized"]):
        ax.specgram(y, NFFT=512, Fs=sr1, noverlap=256, cmap="magma")
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("Hz", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("Time (s)", fontsize=8)
    return fig


def plot_prosody(lang):
    pitch = load_prosody(lang, "pitch")
    energy = load_prosody(lang, "energy")
    duration = load_prosody(lang, "duration")
    if pitch is None or energy is None:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.4), constrained_layout=True)
    axes[0].plot(pitch, color="#c0392b", linewidth=1)
    axes[0].set_title("Pitch (phone-wise)", fontsize=9)
    axes[0].tick_params(labelsize=7)
    axes[1].plot(energy, color="#2c7fb8", linewidth=1)
    axes[1].set_title("Energy (phone-wise)", fontsize=9)
    axes[1].tick_params(labelsize=7)
    if duration is not None and len(duration) == len(pitch):
        for ax in axes:
            ax.set_xlabel("Phone index", fontsize=8)
    return fig


class Engine:
    def __init__(self):
        self.lang = None
        self.pipeline = None

    def ensure(self, lang):
        if self.pipeline is not None and self.lang == lang:
            return
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
            gc.collect()
        config = parse_yaml(CONFIG_PATH, overrides={"lang": lang})
        self.pipeline = STTTSPipeline(
            config=config,
            force_compute=True,
            devices=[torch.device("cpu")],
            config_name="demo",
        )
        self.lang = lang

    def run(self, audio_path, lang):
        if not audio_path:
            raise gr.Error("请先上传音频")
        self.ensure(lang)

        y, sr = librosa.load(audio_path, sr=16000, mono=True)
        if len(y) == 0:
            raise gr.Error("音频为空")
        if len(y) > MAX_SECONDS * 16000:
            y = y[: MAX_SECONDS * 16000]
        duration = len(y) / 16000

        work = Path(tempfile.mkdtemp(prefix="demo_"))
        input_wav = work / "input.wav"
        sf.write(input_wav, y, 16000, subtype="PCM_16")

        utt, spk = "utt1", "spk1"
        (work / "wav.scp").write_text(f"{utt} {input_wav}\n")
        (work / "utt2spk").write_text(f"{utt} {spk}\n")
        (work / "spk2utt").write_text(f"{spk} {utt}\n")
        (work / "spk2gender").write_text(f"{spk} f\n")
        (work / "utt2dur").write_text(f"{utt} {duration:.6f}\n")

        start = time.time()
        output = self.pipeline.run_anonymization_pipeline({"demo": work}, prepare_results=False)
        elapsed = time.time() - start
        anon_path = output["demo"][utt]

        transcript = read_transcript(lang, utt)
        orig_vec = torch.load(
            ROOT / f"results_{lang}" / "original_speaker_embeddings" / "style-embed_2.5_spk-level" / "demo" / "spk-level" / "speaker_vectors.pt",
            map_location="cpu",
        ).float()
        anon_vec = torch.load(
            ROOT / f"results_{lang}" / "anon_speaker_embeddings" / "style-embed_2.5_spk-level" / "demo" / "spk-level" / "speaker_vectors.pt",
            map_location="cpu",
        ).float()
        cosine = float(torch.nn.functional.cosine_similarity(orig_vec, anon_vec))

        spec_fig = plot_spectrograms(str(input_wav), str(anon_path))
        prosody_fig = plot_prosody(lang)
        status = (
            f"语言: {lang} | 音频时长: {duration:.1f}s | 处理耗时: {elapsed:.1f}s\n"
            f"原始/匿名嵌入余弦相似度: {cosine:.3f}（越低越匿名，阈值0.7）\n"
            "注意: CPU推理较慢，上传短音频（3—10秒）体验更好。"
        )
        return str(input_wav), str(anon_path), transcript, status, spec_fig, prosody_fig


ENGINE = Engine()


def run_demo(audio_path, lang):
    return ENGINE.run(audio_path, lang)


with gr.Blocks(title="多语言说话人匿名化") as demo:
    gr.Markdown(
        "# 多语言说话人匿名化复现\n"
        "上传一段英语或德语音频，系统会保留语言内容与韵律，替换说话人身份。\n"
        "流程: Whisper ASR → 韵律提取 → GST说话人嵌入 → WGAN匿名化 → 多语言Toucan TTS。"
    )
    with gr.Row():
        with gr.Column():
            audio_in = gr.Audio(source="upload", type="filepath", label="上传音频（≤15秒）")
            lang_in = gr.Dropdown(["en", "de"], value="en", label="语言")
            btn = gr.Button("开始匿名化", variant="primary")
        with gr.Column():
            audio_orig = gr.Audio(type="filepath", label="原始音频")
            audio_anon = gr.Audio(type="filepath", label="匿名音频")
            transcript = gr.Textbox(label="ASR转录", lines=3)
            status = gr.Textbox(label="运行信息", lines=3)
    with gr.Row():
        spec_plot = gr.Plot(label="频谱对比")
        prosody_plot = gr.Plot(label="韵律（pitch / energy）")

    btn.click(
        run_demo,
        inputs=[audio_in, lang_in],
        outputs=[audio_orig, audio_anon, transcript, status, spec_plot, prosody_plot],
    )
    gr.Markdown("说明: 这是研究原型，匿名化会降低语音自然度；CPU推理速度约每条10—30秒。")


if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860, share=False)
