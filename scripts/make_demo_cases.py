"""Copy a few original/anonymized pairs into demo_cases/ for presentation.

Usage: python scripts/make_demo_cases.py
Output: demo_cases/<case>/original.wav, anonymized.wav, and demo_cases/index.md
"""
import shutil
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo_cases"


def read_pairs(path):
    pairs = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        key, val = line.split(maxsplit=1)
        pairs[key] = val.strip()
    return pairs


def read_text(path):
    return read_pairs(path)


def load_vectors(path):
    return torch.load(path, map_location="cpu").float()


def cosine(a, b):
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-8))


def pick_first_per_speaker(utt2spk, wanted=None):
    by_spk = {}
    for utt in sorted(utt2spk):
        by_spk.setdefault(utt2spk[utt], []).append(utt)
    result = []
    for spk in sorted(by_spk):
        if wanted is not None and spk not in wanted:
            continue
        result.append((spk, by_spk[spk][0]))
    return result


def build_case(name, lang, fmt_dir, utt, spk, gender):
    orig_wavs = read_pairs(fmt_dir / "wav.scp")
    anon_wavs = read_pairs(fmt_dir.parent / f"{fmt_dir.name}_anon" / "wav.scp")
    texts = read_text(fmt_dir / "text")

    case_dir = OUT / name
    case_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(orig_wavs[utt], case_dir / "original.wav")
    shutil.copyfile(anon_wavs[utt], case_dir / "anonymized.wav")

    orig_root = (ROOT / f"results_{lang}" / "original_speaker_embeddings" /
                 "style-embed_2.5_spk-level" / fmt_dir.name)
    anon_root = (ROOT / f"results_{lang}" / "anon_speaker_embeddings" /
                 "style-embed_2.5_spk-level" / fmt_dir.name)

    cos = None
    level = "n/a"
    try:
        orig_dir, anon_dir, key = orig_root / "utt-level", anon_root / "utt-level", utt
        if not (anon_dir / "id2idx").exists():  # anonymization keeps spk-level only
            orig_dir, anon_dir, key = orig_root / "spk-level", anon_root / "spk-level", spk
            level = "spk-level"
        else:
            level = "utt-level"
        o_idx = read_pairs(orig_dir / "id2idx")
        a_idx = read_pairs(anon_dir / "id2idx")
        if key not in o_idx or key not in a_idx:
            raise KeyError(key)
        o_vec = load_vectors(orig_dir / "speaker_vectors.pt")[int(o_idx[key])]
        a_vec = load_vectors(anon_dir / "speaker_vectors.pt")[int(a_idx[key])]
        cos = cosine(o_vec, a_vec)
    except Exception as exc:  # pragma: no cover - diagnostics only
        print(f"  warning: cosine failed for {utt}: {exc}")

    return {
        "name": name,
        "lang": lang,
        "split": fmt_dir.name,
        "utt": utt,
        "spk": spk,
        "gender": gender,
        "level": level,
        "text": texts.get(utt, "").replace("~", "").strip(),
        "cosine": "n/a" if cos is None else f"{cos:.4f}",
    }


def speaker_cosine(lang, split, spk):
    """Return spk-level cosine, or None if unavailable."""
    orig_dir = (ROOT / f"results_{lang}" / "original_speaker_embeddings" /
                "style-embed_2.5_spk-level" / split / "spk-level")
    anon_dir = (ROOT / f"results_{lang}" / "anon_speaker_embeddings" /
                "style-embed_2.5_spk-level" / split / "spk-level")
    try:
        o_idx = read_pairs(orig_dir / "id2idx")
        a_idx = read_pairs(anon_dir / "id2idx")
        o_vec = load_vectors(orig_dir / "speaker_vectors.pt")[int(o_idx[spk])]
        a_vec = load_vectors(anon_dir / "speaker_vectors.pt")[int(a_idx[spk])]
        return cosine(o_vec, a_vec)
    except Exception:
        return None


def ranked_speakers(lang, split, utt2spk):
    """Speakers sorted by ascending spk-level cosine (most anonymized first)."""
    scored = []
    for spk in sorted(set(utt2spk.values())):
        if spk.lower().endswith("none"):  # VoxPopuli has utterances without speaker id
            continue
        cos = speaker_cosine(lang, split, spk)
        if cos is not None:
            scored.append((cos, spk))
    scored.sort()
    return scored


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    cases = []

    # English: two different speakers, most anonymized first
    fmt_en = ROOT / "results_en" / "formatted_data" / "anon_public_en" / "libri_test_trials_f"
    utt2spk_en = read_pairs(fmt_en / "utt2spk")
    spk2first_en = {}
    for utt in sorted(utt2spk_en):
        spk2first_en.setdefault(utt2spk_en[utt], utt)
    for i, (cos, spk) in enumerate(ranked_speakers("en", fmt_en.name, utt2spk_en)[:2], start=1):
        cases.append(build_case(f"en_case{i}_{spk}", "en", fmt_en,
                                spk2first_en[spk], spk, f"f（标记, 候选cos={cos:.2f}）"))

    # German: one female + one male, most anonymized first
    for gender, split in (("f", "vox-de_test_trials_f"), ("m", "vox-de_test_trials_m")):
        fmt_de = ROOT / "results_de" / "formatted_data" / "anon_public_de" / split
        utt2spk_de = read_pairs(fmt_de / "utt2spk")
        cos, spk = ranked_speakers("de", split, utt2spk_de)[0]
        utt = next(u for u in sorted(utt2spk_de) if utt2spk_de[u] == spk)
        cases.append(build_case(f"de_case_{gender}_{spk}", "de", fmt_de, utt, spk, gender))

    lines = ["# 演示案例", "",
             "| 案例 | 语言 | 说话人 | 性别 | 余弦相似度 | 嵌入层级 | 文件 |",
             "|---|---|---|---|---|---|---|"]
    for c in cases:
        lines.append(f"| {c['name']} | {c['lang']} | {c['spk']} | {c['gender']} | "
                     f"{c['cosine']} | {c['level']} | `{c['name']}/` |")
    lines += ["", "## 文本", ""]
    for c in cases:
        lines.append(f"- **{c['name']}**（{c['utt']}）：{c['text']}")
    lines += ["", "> 文本来自流水线的 Whisper 识别结果，不是人工标注，可能含识别错误。",
              ">", "> 匿名化只保留 spk-level 嵌入，因此这里计算的是说话人级余弦（该说话人所有"
              "测试句的平均嵌入）。Web demo 对单条音频实时提取，显示的是 utt-level 值，"
              "两者会有小幅差异。"]
    (OUT / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for c in cases:
        print(f"{c['name']}: cos={c['cosine']} utt={c['utt']} text={c['text'][:50]}")
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()
