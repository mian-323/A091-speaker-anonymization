import argparse
import io
import shutil
from collections import defaultdict
from pathlib import Path

import librosa
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "raw" / "voxpopuli_de_test.parquet"
CLIPS = ROOT / "data" / "vox_de_clips"


def sanitize(utt):
    return utt.replace(":", "-").replace("/", "_").replace(" ", "_")


def write_kaldi(path, utt2spk, utt2dur, texts, spk2gender, enrolls=None, trials=None):
    path.mkdir(parents=True, exist_ok=True)
    spk2utt = defaultdict(list)
    for utt, spk in utt2spk.items():
        spk2utt[spk].append(utt)
    with open(path / "wav.scp", "w") as f:
        for utt in sorted(utt2spk):
            f.write(f"{utt} data/vox_de_clips/{utt}.wav\n")
    with open(path / "utt2spk", "w") as f:
        for utt in sorted(utt2spk):
            f.write(f"{utt} {utt2spk[utt]}\n")
    with open(path / "spk2utt", "w") as f:
        for spk in sorted(spk2utt):
            f.write(f"{spk} {' '.join(sorted(spk2utt[spk]))}\n")
    with open(path / "spk2gender", "w") as f:
        for spk in sorted(spk2utt):
            f.write(f"{spk} {spk2gender[spk]}\n")
    with open(path / "utt2dur", "w") as f:
        for utt in sorted(utt2spk):
            f.write(f"{utt} {utt2dur[utt]:.6f}\n")
    with open(path / "text", "w") as f:
        for utt in sorted(utt2spk):
            f.write(f"{utt} {texts[utt]}\n")
    if enrolls is not None:
        with open(path / "enrolls", "w") as f:
            for utt in enrolls:
                f.write(f"{utt}\n")
    if trials is not None:
        with open(path / "trials", "w") as f:
            for speaker, utt, label in trials:
                f.write(f"{speaker} {utt} {label}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-gender", type=int, default=5)
    ap.add_argument("--n-enroll", type=int, default=5)
    ap.add_argument("--n-trial", type=int, default=8)
    ap.add_argument("--max-dur", type=float, default=15.0)
    ap.add_argument("--min-dur", type=float, default=2.0)
    args = ap.parse_args()

    if not PARQUET.exists():
        raise SystemExit(f"missing {PARQUET}")

    table = pq.read_table(PARQUET)
    rows = table.to_pylist()
    by_spk = defaultdict(list)
    for r in rows:
        by_spk[(r["speaker_id"], r["gender"])].append(r)

    selected = []
    for gender_tag in ["female", "male"]:
        candidates = [
            (spk, items) for (spk, g), items in by_spk.items()
            if g == gender_tag and len(items) >= args.n_enroll + args.n_trial
        ]
        candidates.sort(key=lambda x: (-len(x[1]), x[0]))
        if len(candidates) < args.n_per_gender:
            print(f"warning: only {len(candidates)} {gender_tag} speakers available")
        for spk, items in candidates[: args.n_per_gender]:
            selected.append((spk, gender_tag, items))

    if not selected:
        raise SystemExit("no speakers selected")

    if CLIPS.exists():
        shutil.rmtree(CLIPS)
    CLIPS.mkdir(parents=True, exist_ok=True)

    enroll2spk, enroll2dur, enroll_text = {}, {}, {}
    trial2spk, trial2dur, trial_text = {}, {}, {}
    spk2gender = {}
    enrolls = []
    used = set()

    for spk, gender_tag, items in selected:
        spk_id = f"spk_{spk}"
        g = "f" if gender_tag == "female" else "m"
        spk2gender[spk_id] = g

        # decode candidates and keep short, usable utterances
        usable = []
        for r in items:
            utt = sanitize(r["audio_id"])
            if utt in used:
                continue
            data, sr = sf.read(io.BytesIO(r["audio"]["bytes"]))
            if sr != 16000:
                data = librosa.resample(data, orig_sr=sr, target_sr=16000)
                sr = 16000
            dur = len(data) / sr
            if not (args.min_dur <= dur <= args.max_dur):
                continue
            usable.append((utt, data, sr, dur, r["normalized_text"] or r["raw_text"]))
            if len(usable) >= args.n_enroll + args.n_trial:
                break

        if len(usable) < args.n_enroll + args.n_trial:
            print(f"skip speaker {spk}: only {len(usable)} usable utts")
            continue

        for i, (utt, data, sr, dur, text) in enumerate(usable):
            used.add(utt)
            sf.write(CLIPS / f"{utt}.wav", data, sr, subtype="PCM_16")
            if i < args.n_enroll:
                enroll2spk[utt] = spk_id
                enroll2dur[utt] = dur
                enroll_text[utt] = text
                enrolls.append(utt)
            else:
                trial2spk[utt] = spk_id
                trial2dur[utt] = dur
                trial_text[utt] = text

    # pair trials with enrollment speakers of the same gender
    enroll_speakers = defaultdict(list)
    for spk_id, g in spk2gender.items():
        if any(u in enroll2spk and enroll2spk[u] == spk_id for u in enrolls):
            enroll_speakers[g].append(spk_id)

    trials = []
    for utt, spk in trial2spk.items():
        g = spk2gender[spk]
        for enroll_spk in enroll_speakers[g]:
            label = "target" if enroll_spk == spk else "nontarget"
            trials.append((enroll_spk, utt, label))

    base = ROOT / "data"
    write_kaldi(base / "vox-de_test_enrolls", enroll2spk, enroll2dur, enroll_text, spk2gender, enrolls=enrolls)
    for g, name in [("f", "vox-de_test_trials_f"), ("m", "vox-de_test_trials_m")]:
        t2s = {u: s for u, s in trial2spk.items() if spk2gender[s] == g}
        t2d = {u: trial2dur[u] for u in t2s}
        t2t = {u: trial_text[u] for u in t2s}
        tr = [x for x in trials if x[1] in t2s]
        write_kaldi(base / name, t2s, t2d, t2t, spk2gender, trials=tr)

    print(f"speakers={len(spk2gender)} enroll={len(enroll2spk)} trial={len(trial2spk)} trials={len(trials)}")
    print("written:", base / "vox-de_test_enrolls", base / "vox-de_test_trials_f", base / "vox-de_test_trials_m")


if __name__ == "__main__":
    main()
