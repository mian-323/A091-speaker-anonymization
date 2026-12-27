import argparse
import io
import shutil
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "raw" / "librispeech_test_clean.parquet"
CLIPS = ROOT / "data" / "libri_test_clips"


def write_kaldi(path, utt2spk, utt2dur, texts, enrolls=None, trials=None):
    path.mkdir(parents=True, exist_ok=True)
    spk2utt = defaultdict(list)
    for utt, spk in utt2spk.items():
        spk2utt[spk].append(utt)
    with open(path / "wav.scp", "w") as f:
        for utt in sorted(utt2spk):
            f.write(f"{utt} data/libri_test_clips/{utt}.wav\n")
    with open(path / "utt2spk", "w") as f:
        for utt in sorted(utt2spk):
            f.write(f"{utt} {utt2spk[utt]}\n")
    with open(path / "spk2utt", "w") as f:
        for spk in sorted(spk2utt):
            f.write(f"{spk} {' '.join(sorted(spk2utt[spk]))}\n")
    with open(path / "spk2gender", "w") as f:
        for spk in sorted(spk2utt):
            f.write(f"{spk} f\n")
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
    ap.add_argument("--n-speakers", type=int, default=10)
    ap.add_argument("--n-enroll", type=int, default=8)
    ap.add_argument("--n-trial", type=int, default=12)
    args = ap.parse_args()

    if not PARQUET.exists():
        raise SystemExit(f"missing {PARQUET}")

    table = pq.read_table(PARQUET)
    rows = table.to_pylist()
    by_spk = defaultdict(list)
    for r in rows:
        by_spk[int(r["speaker_id"])].append(r)

    speakers = sorted(by_spk)[: args.n_speakers]
    selected = []
    need = args.n_enroll + args.n_trial
    for spk in speakers:
        items = sorted(by_spk[spk], key=lambda r: r["id"])
        usable = []
        for r in items:
            try:
                info = sf.info(io.BytesIO(r["audio"]["bytes"]))
                dur = info.frames / info.samplerate
            except Exception:
                continue
            if 2.0 <= dur <= 15.0:
                usable.append(r)
            if len(usable) >= need:
                break
        if len(usable) < need:
            print(f"skip speaker {spk}: only {len(usable)} short utts")
            continue
        selected.append((spk, usable[: args.n_enroll], usable[args.n_enroll:need]))

    if not selected:
        raise SystemExit("no speakers selected")

    if CLIPS.exists():
        shutil.rmtree(CLIPS)
    CLIPS.mkdir(parents=True, exist_ok=True)

    enroll2spk, enroll2dur, enroll_text = {}, {}, {}
    trial2spk, trial2dur, trial_text = {}, {}, {}
    enrolls = []

    for spk, enroll_items, trial_items in selected:
        spk_id = f"spk_{spk}"
        enroll_ids = {x["id"] for x in enroll_items}
        for r in enroll_items + trial_items:
            utt = r["id"]
            audio = r["audio"]["bytes"]
            data, sr = sf.read(io.BytesIO(audio))
            if sr != 16000:
                raise SystemExit(f"{utt}: unexpected sr {sr}")
            sf.write(CLIPS / f"{utt}.wav", data, sr, subtype="PCM_16")
            dur = len(data) / sr
            if utt in enroll_ids:
                enroll2spk[utt] = spk_id
                enroll2dur[utt] = dur
                enroll_text[utt] = r["text"]
                enrolls.append(utt)
            else:
                trial2spk[utt] = spk_id
                trial2dur[utt] = dur
                trial_text[utt] = r["text"]

    trials = []
    for utt, spk in trial2spk.items():
        for enroll_spk, _, _ in selected:
            enroll_spk_id = f"spk_{enroll_spk}"
            label = "target" if enroll_spk_id == spk else "nontarget"
            trials.append((enroll_spk_id, utt, label))

    base = ROOT / "data"
    write_kaldi(base / "libri_test_enrolls", enroll2spk, enroll2dur, enroll_text, enrolls=enrolls)
    write_kaldi(base / "libri_test_trials_f", trial2spk, trial2dur, trial_text, trials=trials)

    print(f"speakers={len(selected)} enroll_utts={len(enroll2spk)} trial_utts={len(trial2spk)} trials={len(trials)}")
    print("written:", base / "libri_test_enrolls", base / "libri_test_trials_f")


if __name__ == "__main__":
    main()
