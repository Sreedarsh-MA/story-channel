"""Story-channel assembler: images + narration -> finished 1920x1080 video.

    python make_story.py episodes/pending/<slug>
    python make_story.py --pending

Episode folder layout:
    episode.json     title, youtube meta, optional music/thumbnail
    script.txt       one block per image, blank line between blocks
    images/          001.jpg, 002.jpg, ... (sorted order = script order)
    narration.wav    exported from Voice Studio (mp3/m4a/flac also accepted)

Narration has no word timings, so faster-whisper transcribes it once and each
script block is matched against the word stream. Timings are cached in
work/<slug>/words.json, so reruns skip transcription.
"""
import argparse, difflib, glob, json, math, os, re, shutil, subprocess, sys, time, wave
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 44100
FPS = 30
W, H = 1920, 1080
GW, GH = 2304, 1296          # working size before zoompan (less jitter)
CF = 0x08000000
DESKTOP = os.path.join(os.path.expanduser("~"), "Desktop", "Story Videos")
FONT_BOLD = r"C:\Windows\Fonts\arialbd.ttf"
FONT = r"C:\Windows\Fonts\arial.ttf"

FF = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
FP = os.environ.get("FFPROBE") or shutil.which("ffprobe")
if not FF or not FP:
    sys.exit("ffmpeg/ffprobe not found on PATH. Install ffmpeg or set FFMPEG / FFPROBE.")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def run(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", creationflags=CF, **kw)


def ffprobe_duration(path):
    out = run([FP, "-v", "error", "-show_entries", "format=duration",
               "-of", "default=nw=1:nk=1", path])
    return float((out.stdout or "0").strip() or 0)


# ---------------------------------------------------------------- inputs

def load_episode(folder):
    cfg = json.load(open(os.path.join(folder, "episode.json"), encoding="utf-8-sig"))
    narr = cfg.get("narration")
    if not narr or not os.path.isfile(narr):
        for f in ("narration.wav", "narration.mp3", "narration.m4a", "narration.flac"):
            p = os.path.join(folder, f)
            if os.path.isfile(p):
                narr = p
                break
    if narr and not os.path.isfile(narr):
        narr = None

    img_dir = os.path.join(folder, "images")
    if not os.path.isdir(img_dir):
        raise SystemExit("no images/ folder in " + folder)
    imgs = sorted(f for f in os.listdir(img_dir)
                  if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
    if not imgs:
        raise SystemExit("images/ is empty")

    blocks = cfg.get("lines")
    if not blocks:
        p = os.path.join(folder, "script.txt")
        if not os.path.isfile(p):
            raise SystemExit("no script.txt and no \"lines\" in episode.json")
        raw = open(p, encoding="utf-8-sig").read()
        blocks = [re.sub(r"\s+", " ", b).strip() for b in re.split(r"\n\s*\n", raw) if b.strip()]
    if not blocks:
        raise SystemExit("script.txt has no blocks")
    if len(blocks) != len(imgs):
        raise SystemExit(f"{len(blocks)} script blocks vs {len(imgs)} images - "
                         "they must match 1:1; separate blocks with a blank line "
                         "and name images 001.jpg, 002.jpg, ...")
    return cfg, narr, img_dir, imgs, blocks


# ---------------------------------------------------------------- alignment

def get_words(narr, work, model_name):
    cache = os.path.join(work, "words.json")
    if os.path.isfile(cache):
        log(f"words: cached ({cache})")
        return json.load(open(cache, encoding="utf-8"))
    log(f"whisper: transcribing with {model_name} (one-time per episode)")
    from faster_whisper import WhisperModel
    model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=4)
    segments, _ = model.transcribe(narr, language="en", word_timestamps=True,
                                   beam_size=5, vad_filter=False)
    words = []
    for seg in segments:
        for w in (seg.words or []):
            if w.word.strip():
                words.append({"w": w.word.strip(),
                              "t": round(float(w.start), 3),
                              "d": round(float(max(0.05, w.end - w.start)), 3)})
    json.dump(words, open(cache, "w", encoding="utf-8"), ensure_ascii=False)
    log(f"words: {len(words)} transcribed")
    return words


def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def align(blocks, words, total):
    if not words:
        step = total / max(1, len(blocks))
        return [i * step for i in range(len(blocks))]
    toks = [(tokenize(w["w"]) or [""])[0] for w in words]
    starts, cursor = [], 0
    for i, block in enumerate(blocks):
        bt = tokenize(block)
        anchors = [x for x in bt[:5] if not x.isdigit()][:2] or bt[:1]
        idx = None
        if anchors:
            for j in range(cursor, len(words)):
                if toks[j] == anchors[0]:
                    if len(anchors) == 1 or any(
                            toks[k] == anchors[1] for k in range(j + 1, min(j + 7, len(words)))):
                        idx = j
                        break
            if idx is None:
                for j in range(cursor, len(words)):
                    if toks[j] == anchors[0]:
                        idx = j
                        break
        if idx is None:
            prop = sum(len(b) for b in blocks[:i]) / sum(len(b) for b in blocks)
            idx = min(range(len(words)), key=lambda j: abs(words[j]["t"] - prop * total))
        starts.append(words[idx]["t"])
        cursor = idx + 1

    out, prev = [], -1.0
    for i, s in enumerate(starts):
        s = max(0.0, min(s - 0.20, total - 0.6))
        if i > 0:
            s = max(s, prev + 0.8)
        out.append(s)
        prev = s
    out[0] = 0.0
    return out


def caption_words(blocks, words, scenes, total):
    """Use the script's own words for captions, timed by whisper.

    Whisper mishears names and numbers ("Lemonice", "5" for "five"), so only
    its timings are kept: each block's script words are aligned to the spoken
    words, and any that whisper dropped get interpolated between neighbours.
    """
    def norm(s):
        return re.sub(r"[^a-z0-9']", "", s.lower())

    out = []
    for i, block in enumerate(blocks):
        st = scenes[i]["start"]
        en = scenes[i + 1]["start"] if i + 1 < len(scenes) else total
        heard = [w for w in words if st - 0.15 <= w["t"] < en - 0.05]
        shown = block.split()
        if not shown:
            continue
        a = [norm(w) for w in shown]
        b = [norm(w["w"]) for w in heard]
        times = [None] * len(shown)
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
                None, a, b, autojunk=False).get_opcodes():
            if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
                for k in range(i2 - i1):
                    times[i1 + k] = heard[j1 + k]

        known = [k for k, t in enumerate(times) if t]
        if not known:
            each = max(0.12, (en - st - 0.3) / len(shown))
            times = [{"t": st + k * each, "d": each * 0.9}
                     for k in range(len(shown))]
        else:
            if known[0] > 0:
                step = (times[known[0]]["t"] - st) / known[0]
                for k in range(known[0]):
                    times[k] = {"t": st + k * step, "d": step * 0.9}
            for p, n in zip(known, known[1:]):
                if n > p + 1:
                    step = (times[n]["t"] - times[p]["t"] - times[p]["d"]) / (n - p - 1)
                    step = max(0.08, step)
                    base = times[p]["t"] + times[p]["d"]
                    for k in range(p + 1, n):
                        times[k] = {"t": base + (k - p - 1) * step, "d": step * 0.9}
            if known[-1] < len(shown) - 1:
                base = times[known[-1]]["t"] + times[known[-1]]["d"]
                end = max(base + 0.2, en - 0.3)
                step = (end - base) / (len(shown) - 1 - known[-1])
                for k in range(known[-1] + 1, len(shown)):
                    times[k] = {"t": base + (k - known[-1] - 1) * step, "d": step * 0.9}

        for word, t in zip(shown, times):
            out.append({"w": word, "t": max(st, t["t"]), "d": max(0.08, t["d"])})
    return out


def build_scenes(cfg, imgs, starts, total):
    scenes = []
    for i, name in enumerate(imgs):
        start = starts[i]
        end = starts[i + 1] if i + 1 < len(starts) else total
        if end - start < 1.0:
            end = min(total, start + 1.0)
        scenes.append({"image": name, "start": start, "end": end, "dur": end - start,
                       "line": cfg.get("lines", [""] * len(imgs))[i]})
    return scenes


# ---------------------------------------------------------------- captions

def ass_time(t):
    cs = int(round(t * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m}:{s:02d}.{cs:02d}"


def srt_time(t):
    ms = int(round(t * 1000))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def chunk_words(words):
    chunks, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        gap = words[i + 1]["t"] - (w["t"] + w["d"]) if i + 1 < len(words) else 9.0
        if len(cur) >= 4 or gap > 0.35:
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    merged = []
    for ch in chunks:
        if merged and len(ch) == 1 and len(merged[-1]) < 5:
            merged[-1].extend(ch)
        else:
            merged.append(ch)
    return merged


HEADER = """[Script Info]
Title: {title}
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Lyric,Arial,64,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,5,1,2,80,80,78,1
Style: Title,Arial,88,&H0000D6FF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,2,8,60,60,140,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def build_subs(cfg, words, scenes, work, out_dir):
    events, srt, idx = [], [], 0
    chunks = chunk_words(words)
    for k, ch in enumerate(chunks):
        st = max(0.0, ch[0]["t"] - 0.03)
        en = ch[-1]["t"] + ch[-1]["d"] + 0.35
        if k + 1 < len(chunks):
            en = min(en, chunks[k + 1][0]["t"] - 0.04)
        if en - st < 0.55:
            en = st + 0.55
        text = " ".join(w["w"] for w in ch).strip()
        text = text.replace("{", "(").replace("}", ")")
        events.append(f"Dialogue: 0,{ass_time(st)},{ass_time(en)},Lyric,,0,0,0,,"
                      f"{{\\fad(100,100)}}{text}")
        idx += 1
        srt.append(f"{idx}\n{srt_time(st)} --> {srt_time(en)}\n{text}\n")

    if cfg.get("hook"):
        events.insert(0, f"Dialogue: 1,{ass_time(0.3)},{ass_time(min(3.6, scenes[0]['end']))},"
                         f"Title,,0,0,0,,{{\\fad(300,300)}}{cfg['hook']}")
    subs = os.path.join(work, "subs.ass")
    with open(subs, "w", encoding="utf-8") as fh:
        fh.write(HEADER.format(title=cfg["title"].replace("\n", " ")) + "\n".join(events) + "\n")
    with open(os.path.join(out_dir, "captions.srt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(srt))
    return subs


# ---------------------------------------------------------------- images

def norm_image(src, dst):
    """Cover-crop to 16:9 with a slight upward bias so faces survive the crop."""
    im = Image.open(src).convert("RGB")
    w, h = im.size
    target = GW / GH
    if w / h > target:
        keep = int(h * target)
        x = (w - keep) // 2
        im = im.crop((x, 0, x + keep, h))
    else:
        keep = int(w / target)
        y = int((h - keep) * 0.38)
        im = im.crop((0, y, w, y + keep))
    im = im.resize((GW, GH), Image.LANCZOS)
    im = im.filter(ImageFilter.UnsharpMask(radius=2, percent=55, threshold=3))
    im.save(dst, quality=95)


# ---------------------------------------------------------------- audio

def decode_mono(path):
    r = subprocess.run([FF, "-v", "error", "-i", path, "-f", "s16le",
                        "-ac", "1", "-ar", str(SR), "-"],
                       capture_output=True, creationflags=CF)
    if r.returncode != 0:
        raise RuntimeError("decode failed: " + r.stderr.decode("utf-8", "replace")[:400])
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def build_mix(narr, total, cfg, work):
    narr_audio = decode_mono(narr)
    n = int((total + 0.2) * SR)
    mix = np.zeros(n, dtype=np.float32)
    ln = min(len(narr_audio), n)
    mix[:ln] += narr_audio[:ln]

    music_path = cfg.get("music")
    if music_path and os.path.isfile(music_path):
        mu = decode_mono(music_path)
        if len(mu):
            reps = int(math.ceil(n / len(mu)))
            bed = np.tile(mu, reps)[:n].copy()
            fi = min(int(2.0 * SR), n)
            if fi:
                bed[:fi] *= np.linspace(0, 1, fi)
                bed[-fi:] *= np.linspace(1, 0, fi)
            mix += bed * float(cfg.get("music_volume", 0.10))
    else:
        log("music: none configured (set \"music\" in episode.json)")

    peak = float(np.max(np.abs(mix))) or 1.0
    mix = mix / max(1.0, peak / 0.95) * 0.95
    pcm = np.repeat((np.clip(mix, -1, 1) * 32767).astype(np.int16)[:, None], 2, axis=1)
    wav = os.path.join(work, "mix.wav")
    with wave.open(wav, "wb") as fh:
        fh.setnchannels(2)
        fh.setsampwidth(2)
        fh.setframerate(SR)
        fh.writeframes(pcm.tobytes())
    return wav


# ---------------------------------------------------------------- render

def render(scenes, work, out_file, subs, wav_file):
    segs = []
    for i, sc in enumerate(scenes):
        frames = max(2, int(round(sc["dur"] * FPS)))
        rate = 0.09 / frames
        if i % 2 == 0:
            z = f"min(1+{rate:.6f}*on,1.09)"
        else:
            z = f"max(1.09-{rate:.6f}*on,1.0)"
        vf = (f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
              f"d={frames}:s={W}x{H}:fps={FPS},format=yuv420p")
        seg = os.path.join(work, f"seg{i:04d}.mp4")
        r = run([FF, "-y", "-i", os.path.join(work, "img", sc["image"].rsplit(".", 1)[0] + ".jpg"),
                 "-vf", vf, "-frames:v", str(frames), "-an", "-c:v", "libx264",
                 "-preset", "veryfast", "-crf", "18", seg])
        if r.returncode != 0:
            raise RuntimeError("segment failed:\n" + r.stderr[-1200:])
        segs.append(seg)
        if i % 25 == 0 or i == len(scenes) - 1:
            log(f"  scene {i + 1}/{len(scenes)} {sc['image']} {sc['dur']:.1f}s")

    lst = os.path.join(work, "segments.txt")
    with open(lst, "w", encoding="utf-8") as fh:
        for s in segs:
            fh.write("file '" + s.replace("\\", "/") + "'\n")
    silent = os.path.join(work, "silent.mp4")
    r = run([FF, "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", silent])
    if r.returncode != 0:
        raise RuntimeError("concat failed:\n" + r.stderr[-1200:])

    args = [FF, "-y", "-i", silent, "-i", wav_file, "-vf", "ass=subs.ass",
            "-af", "loudnorm=I=-15:TP=-1.2:LRA=9",
            "-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq",
            "-rc", "vbr", "-cq", "19", "-b:v", "0", "-maxrate", "12M",
            "-pix_fmt", "yuv420p", "-r", str(FPS),
            "-c:a", "aac", "-b:a", "192k", "-ar", str(SR),
            "-movflags", "+faststart", "-shortest", out_file]
    r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", cwd=work, creationflags=CF)
    if r.returncode != 0:
        log("NVENC failed, using libx264")
        args = [FF, "-y", "-i", silent, "-i", wav_file, "-vf", "ass=subs.ass",
                "-af", "loudnorm=I=-15:TP=-1.2:LRA=9",
                "-c:v", "libx264", "-preset", "medium", "-crf", "19",
                "-pix_fmt", "yuv420p", "-r", str(FPS),
                "-c:a", "aac", "-b:a", "192k", "-ar", str(SR),
                "-movflags", "+faststart", "-shortest", out_file]
        r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", cwd=work, creationflags=CF)
        if r.returncode != 0:
            raise RuntimeError("final encode failed:\n" + r.stderr[-1500:])


# ---------------------------------------------------------------- artwork

def make_thumb(cfg, images, out_dir):
    th = cfg.get("thumbnail", {})
    l1 = th.get("line1", cfg["title"].upper())
    l2 = th.get("line2", "")
    im = Image.open(os.path.join(images, sorted(os.listdir(images))[0])).convert("RGB")
    bg = im.resize((1280, int(1280 * im.height / im.width)), Image.LANCZOS)
    top = (bg.height - 720) // 2
    bg = bg.crop((0, top, 1280, top + 720)).filter(ImageFilter.GaussianBlur(20))
    fg = im.resize((int(im.width * 700 / im.height), 700), Image.LANCZOS)
    if fg.width > 1240:
        fg = fg.crop(((fg.width - 1240) // 2, 0, (fg.width - 1240) // 2 + 1240, 700))
    bg.paste(fg, ((1280 - fg.width) // 2, 10))
    d = ImageDraw.Draw(bg)
    f1 = ImageFont.truetype(FONT_BOLD, 96)
    box = d.textbbox((0, 0), l1, font=f1, stroke_width=10)
    scale = min(1.0, 1180 / max(1, box[2] - box[0]))
    if scale < 1.0:
        f1 = ImageFont.truetype(FONT_BOLD, max(40, int(96 * scale)))
        box = d.textbbox((0, 0), l1, font=f1, stroke_width=10)
    d.text(((1280 - (box[2] - box[0])) // 2, 26), l1, font=f1, fill=(255, 255, 255),
           stroke_width=10, stroke_fill=(10, 10, 10))
    if l2:
        f2 = ImageFont.truetype(FONT_BOLD, 56)
        b2 = d.textbbox((0, 0), l2, font=f2, stroke_width=8)
        d.text(((1280 - (b2[2] - b2[0])) // 2, 634), l2, font=f2, fill=(255, 214, 0),
               stroke_width=8, stroke_fill=(10, 10, 10))
    bg.save(os.path.join(out_dir, "thumbnail.jpg"), quality=94)


def contact_sheet(cfg, work, scenes, out_dir):
    cols = min(6, len(scenes))
    rows = math.ceil(len(scenes) / cols)
    tw, th_ = 300, 169
    sheet = Image.new("RGB", (cols * 310, rows * 210), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    f = ImageFont.truetype(FONT, 22)
    for i, sc in enumerate(scenes):
        t = Image.open(os.path.join(work, "img", sc["image"].rsplit(".", 1)[0] + ".jpg"))
        t.thumbnail((tw, th_))
        x, y = (i % cols) * 310 + 5, (i // cols) * 210 + 5
        sheet.paste(t, (x, y))
        d.text((x + 2, y + th_ + 4), f"{i + 1}: {sc['start']:.1f}s", font=f, fill=(230, 230, 230))
    path = os.path.join(out_dir, "contact_sheet.jpg")
    sheet.save(path, quality=92)
    return path


def write_notes(cfg, scenes, total, out_dir):
    yt = cfg.get("youtube", {})
    lines = [f'Title:\n{yt.get("title", cfg["title"])}', "",
             f'Description:\n{yt.get("description", "")}', "",
             f'Tags:\n{yt.get("tags", "")}', "",
             f"Runtime: {total / 60:.1f} min | scenes: {len(scenes)}",
             "Upload: attach captions.srt (YouTube Studio > Subtitles), custom thumbnail.jpg"]
    with open(os.path.join(out_dir, "upload_notes.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


# ---------------------------------------------------------------- main

def assemble_vo(folder, work, cfg):
    """Join Voice Studio's per-block WAVs into one narration track.

    Returns the wav path plus the exact start time of every block - the
    synthesizer already knows where each block begins, so scene cuts don't
    depend on whisper guessing where a sentence started.
    """
    vo_dir = os.path.join(folder, "vo")
    files = (sorted(f for f in os.listdir(vo_dir) if f.lower().endswith(".wav"))
             if os.path.isdir(vo_dir) else [])
    if not files:
        raise SystemExit("no narration file and no vo/ blocks in " + folder)
    gap = int(float(cfg.get("voice", {}).get("gap", 0.4)) * SR)
    parts = [decode_mono(os.path.join(vo_dir, f)) for f in files]
    log(f"narration: joining {len(parts)} Voice Studio blocks")
    n = sum(len(p) for p in parts) + gap * (len(parts) - 1) + SR // 2
    mix = np.zeros(n, dtype=np.float32)
    starts, pos = [], 0
    for p in parts:
        starts.append(pos / SR)
        mix[pos:pos + len(p)] += p
        pos += len(p) + gap
    peak = float(np.max(np.abs(mix))) or 1.0
    mix = mix / max(1.0, peak / 0.95) * 0.95
    wav = os.path.join(work, "narration.wav")
    with wave.open(wav, "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(SR)
        fh.writeframes((np.clip(mix, -1, 1) * 32767).astype(np.int16).tobytes())
    return wav, starts


def process(folder, model_name="base.en"):
    cfg, narr, img_dir, imgs, blocks = load_episode(folder)
    if "lines" not in cfg:
        cfg["lines"] = blocks
    slug = cfg.get("slug") or os.path.basename(os.path.normpath(folder))
    work = os.path.join(HERE, "work", slug)
    out_dir = os.path.join(HERE, "out", slug)
    os.makedirs(os.path.join(work, "img"), exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    vo_starts = None
    if not narr:
        narr, vo_starts = assemble_vo(folder, work, cfg)
    narr_dur = ffprobe_duration(narr)
    total = narr_dur + 0.9
    log(f"=== {cfg['title']} ({slug})")
    log(f"narration {narr_dur:.1f}s | {len(imgs)} images | {len(blocks)} script blocks")

    for name in imgs:
        dst = os.path.join(work, "img", name.rsplit(".", 1)[0] + ".jpg")
        if not os.path.isfile(dst):
            norm_image(os.path.join(img_dir, name), dst)
    log("images normalized")

    words = get_words(narr, work, model_name)
    if vo_starts and len(vo_starts) == len(blocks):
        starts = vo_starts
        log("scenes: exact Voice Studio block times")
    else:
        starts = align(blocks, words, narr_dur)
    scenes = build_scenes(cfg, imgs, starts, total)
    gaps = [round(scenes[i + 1]["start"] - scenes[i]["start"], 2) for i in range(len(scenes) - 1)]
    log(f"timeline {total:.1f}s | scene lengths {gaps[:12]}{'...' if len(gaps) > 12 else ''}")

    subs = build_subs(cfg, caption_words(blocks, words, scenes, total), scenes, work, out_dir)
    wav_file = build_mix(narr, total, cfg, work)
    out_file = os.path.join(out_dir, slug + ".mp4")
    log("render...")
    render(scenes, work, out_file, subs, wav_file)

    make_thumb(cfg, img_dir, out_dir)
    sheet = contact_sheet(cfg, work, scenes, out_dir)
    write_notes(cfg, scenes, total, out_dir)
    json.dump({"narration_duration": narr_dur, "total": total,
               "scenes": [{"image": s["image"], "start": round(s["start"], 2),
                           "end": round(s["end"], 2)} for s in scenes]},
              open(os.path.join(out_dir, "timings.json"), "w", encoding="utf-8"), indent=1)

    safe_title = re.sub(r'[<>:"/\\|?*]', "-", cfg["title"]).strip(" .")
    dest = os.path.join(DESKTOP, safe_title)
    os.makedirs(dest, exist_ok=True)
    for name, src in (("video.mp4", out_file),
                      ("captions.srt", os.path.join(out_dir, "captions.srt")),
                      ("thumbnail.jpg", os.path.join(out_dir, "thumbnail.jpg")),
                      ("timings.json", os.path.join(out_dir, "timings.json")),
                      ("upload_notes.txt", os.path.join(out_dir, "upload_notes.txt"))):
        shutil.copy2(src, os.path.join(dest, name))
    log(f"DONE {out_file} ({ffprobe_duration(out_file):.1f}s, "
        f"{os.path.getsize(out_file) / 1e6:.1f} MB)")
    log(f"Desktop copy: {dest}")
    try:
        subprocess.Popen(["cmd", "/c", "start", "", sheet], close_fds=True)
    except OSError:
        pass
    return out_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode", nargs="?")
    ap.add_argument("--pending", action="store_true")
    ap.add_argument("--model", default="base.en", help="faster-whisper model (base.en/small.en)")
    args = ap.parse_args()
    if args.pending:
        todo = sorted(d for d in glob.glob(os.path.join(HERE, "episodes", "pending", "*"))
                      if os.path.isdir(d))
        if not todo:
            print("no episode folders in episodes/pending")
            return
        for folder in todo:
            process(folder, args.model)
            shutil.move(folder, os.path.join(HERE, "episodes", "done", os.path.basename(folder)))
            log("moved episode to episodes/done")
    elif args.episode:
        process(args.episode, args.model)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
