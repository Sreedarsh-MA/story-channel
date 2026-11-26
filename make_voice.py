"""Synthesize an episode's script with Voice Studio's own OmniVoice engine.

Runs inside Voice Studio's bundled venv (see make_voice.bat). Loads the model
once, then generates one WAV per script block into <episode>/vo/.

    make_voice.bat episodes\\pending\\jude_finch_ep1

Voice mode from episode.json:
    "clone"  -> ref_audio + ref_text (identical voice for every block)
    "design" -> instruct tags only (one of: male/female, age, pitch, accent)
"""
import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

# Voice Studio keeps its model cache under LOCALAPPDATA; reuse it so the model
# is not downloaded twice.
_local_appdata = os.environ.get("LOCALAPPDATA", os.path.expanduser("~"))
os.environ.setdefault("HF_HUB_CACHE", os.path.join(_local_appdata, "OmniVoice", "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torchaudio

from omnivoice.models.omnivoice import OmniVoice
from omnivoice.utils.dtype import tts_dtype_name


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def load_blocks(folder):
    raw = open(os.path.join(folder, "script.txt"), encoding="utf-8-sig").read()
    return [re.sub(r"\s+", " ", b).strip() for b in re.split(r"\n\s*\n", raw) if b.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode")
    ap.add_argument("--steps", type=int)
    args = ap.parse_args()

    folder = os.path.abspath(args.episode)
    cfg = json.load(open(os.path.join(folder, "episode.json"), encoding="utf-8-sig"))
    voice = cfg.get("voice", {})
    steps = args.steps or int(voice.get("steps", 32))
    blocks = load_blocks(folder)

    ref = voice.get("ref_audio")
    if ref and not os.path.isabs(ref):
        ref = os.path.join(folder, ref)
    ref = ref if ref and os.path.isfile(ref) else None
    ref_text = voice.get("ref_text") if ref else None
    instruct = None if ref else voice.get("instruct", "male, young adult, low pitch, american accent")

    out_dir = os.path.join(folder, "vo")
    os.makedirs(out_dir, exist_ok=True)
    log(f"voice: {'clone ' + os.path.basename(ref) if ref else 'design: ' + instruct} | "
        f"{steps} steps | {len(blocks)} blocks")

    model = OmniVoice.from_pretrained(
        "k2-fsa/OmniVoice", device_map="cpu", dtype=getattr(torch, tts_dtype_name("cpu")))
    log("model loaded")

    for i, block in enumerate(blocks):
        out = os.path.join(out_dir, f"s{i + 1:03d}.wav")
        if os.path.isfile(out):
            log(f"block {i + 1}/{len(blocks)} exists")
            continue
        t0 = time.time()
        audios = model.generate(
            text=block, language="English",
            ref_audio=ref, ref_text=ref_text, instruct=instruct,
            duration=None, num_step=steps, guidance_scale=2.0, speed=1.0,
            t_shift=0.1, denoise=True, postprocess_output=True,
            layer_penalty_factor=5.0, position_temperature=5.0, class_temperature=0.0)
        torchaudio.save(out, audios[0], model.sampling_rate)
        dur = audios[0].shape[-1] / model.sampling_rate
        log(f"block {i + 1}/{len(blocks)}: {dur:.1f}s audio in {time.time() - t0:.0f}s")
    open(os.path.join(out_dir, "done.txt"), "w").write("ok")
    log("all blocks done")


if __name__ == "__main__":
    main()
