# StoryChannel pipeline

One command turns images + a narration file into a finished 1920x1080 story
video: scene timing, karaoke captions, slow zoom, loudness, thumbnail,
captions.srt and upload notes.

## Run

    python make_story.py episodes\pending\my-story

or `python make_story.py --pending` for every folder in `episodes\pending\`.

Needs Python 3.10+, `pillow`, `numpy`, `faster-whisper`, and `ffmpeg` on PATH
(or set `FFMPEG` / `FFPROBE`). The caption renderer uses the Windows Arial
fonts, so the pipeline currently runs on Windows.

Output: `out\<slug>\` plus a copy in `Desktop\Story Videos\<title>\`.
A contact sheet opens at the end - each thumbnail shows its scene start time,
so you can see at a glance whether the picture changes at the right moment.

## Episode folder (one per video)

    episodes\pending\my-story\
      episode.json
      script.txt
      narration.wav      <- optional: whole narration as one file (wav/mp3/m4a/flac)
      vo\s001.wav ...     <- optional: per-block clips from make_voice.bat
      images\001.jpg, 002.jpg, 003.jpg, ...   <- sorted order = script order

If `narration.wav` is missing, the pipeline joins `vo\*.wav` in order with
the `voice.gap` pause and peak-normalizes the result.

`script.txt`: one block per image, a **blank line between blocks**. The block
count must equal the image count, or the script stops with an error.

## Voice Studio automation

`make_voice.bat episodes\pending\my-story` generates one WAV per script block
using Voice Studio's own COQUI/OmniVoice runtime (CPU). It reads `voice` from
episode.json:

    "voice": {
      "mode": "clone",                  // or "design"
      "ref_audio": "voice_ref.wav",     // 5-10s clean sample, for clone
      "ref_text": "exact words spoken in the sample",
      "instruct": "male, middle-aged, low pitch, american accent",
      "steps": 16,                      // 16 = fast, 32 = best quality
      "gap": 0.4                        // pause between blocks, seconds
    }

Clone mode keeps the same voice across all blocks; design mode re-designs a
voice per block (slower and can drift, but needs no sample). `instruct` must
use OmniVoice's exact vocabulary: gender, age, pitch, optional "whisper",
optional accent. Existing `vo\sNNN.wav` files are skipped, so you can stop
and resume. Log: `work\<slug>\voice.log`.

The reference clip itself can be made in design mode once, at 32 steps,
using a line from the story; save it as `voice_ref.wav`.

## How pictures stay in sync with the voice

When narration comes from `vo\` blocks, every scene cut uses the exact
synthesized block start - no guessing. One long `narration.wav` has no
timings, so the pipeline falls back to faster-whisper and matches each script
block to the transcribed word stream.

Captions are always built from the script's own words (whisper mishears
names and numbers); whisper supplies only the timing, and dropped words are
interpolated. Results are cached in `work\<slug>\words.json`, so later runs
(new image, different music) skip transcription entirely.

Prefer the `vo\` blocks: one TTS call per block keeps the same voice and
gives exact scene boundaries.

## episode.json

    {
      "slug": "my-story",
      "title": "The Lighthouse Keeper's Last Night",
      "thumbnail": { "line1": "A STORM WAS COMING", "line2": "NOBODY LISTENED" },
      "music": "C:\\Music\\beds\\tense.mp3",
      "music_volume": 0.10,
      "youtube": { "title": "...", "description": "...", "tags": "..." }
    }

`music` is optional. Use a track you have rights to (YouTube Audio Library).

## Images

Generate 16:9 or 3:2 images with any image tool and drop them in
`images\`. The pipeline cover-crops to 16:9 with a slight upward bias so faces
survive; square images lose their top and bottom edges.

For a series, keep one character reference image and reuse it in every prompt
(or attach it as a reference image) - otherwise the faces drift between scenes.

## Captions

- Burned into the video: white Arial, 2-4 words per line (reference style)
- `captions.srt` in the output folder: upload in YouTube Studio > Subtitles

Reruns are cheap: segments re-render (~0.4x realtime on the GTX 1650 via
NVENC), transcription does not repeat.

## Caveat on the demo

`demo_revenge` uses three stills pulled from the reference video as placeholders
- replace them before publishing anything.
