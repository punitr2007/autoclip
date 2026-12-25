# Hindi & Spiritual Discourse ('Pravachan') Pipeline

AutoClip now includes end-to-end native support for Hindi (`hi`) transcription, Devanagari typography, terminology normalization, low-res VCD cleanup, optional 4x Real-ESRGAN upscaling, and portrait Shorts rendering.

## What Was Added

1. **Hindi ASR (`LanguageCode.HINDI = "hi"`) & `--no-vad`:**
   - Pause-heavy Hindi lectures lose ~20% of spoken lines under aggressive Silero VAD. Pass `--no-vad` on `autoclip ingest` (or use `autoclip pravachan transcribe`, which disables VAD by default) with `large-v3-turbo`.
   - Windows NVIDIA `cublas` / `cudnn` pip runtime DLL paths are automatically registered before CUDA Whisper loads (`register_cuda_dll_paths()`).
   - Post-filters `[BLANK_AUDIO]` / `(silence)` artifacts emitted when VAD is disabled.

2. **Bundled Devanagari Typography (Zero Tofu Boxes):**
   - Bundles `NotoSansDevanagari-Bold.ttf` and `NotoSansDevanagari-Regular.ttf` in `backend/assets/fonts/`.
   - Local covers (`cover_design.py`), Studio titles (`title_art.py`, `title_materials.py`, `titles.py`), classic exports (`publish_export.py`), and `libass` HarfBuzz subtitles automatically select Devanagari faces instead of falling back to `NotoSansSC.ttf`.
   - `caption_layout.py` treats Devanagari virama (`्`) and vowel signs as indivisible units so lines wrap strictly between words.

3. **Hindi / Santmat Glossary & Punctuation Normalization:**
   - `backend/utils/hindi_glossary.py` + `backend/presets/glossary_hi.json` apply Unicode-boundary-safe Devanagari normalization across `.srt`, `.txt`, and `.words.json`, normalize listed nukta forms, restore Hindi danda (`।`) while preserving ellipses/English periods, and flag low-confidence cues (`⟨unclear⟩`).

4. **Dedicated Batch Pipeline (`autoclip pravachan`) & Windows Cache-Safe Launcher:**
   - Supports corrupted VCD container headers (constant 25 fps + linear 48 kHz remux fallback and `ffprobe` stream validation).
   - Optional 4x `realesrgan-x4plus` upscaling (`-g 0 -t 360 -j 1:1:2` single-tile profile for 4 GB GPUs) or fast `hqdn3d` + `lanczos` + `unsharp` portrait upscale.
   - Two-pass `-14 LUFS` `loudnorm` + `-1.5 dBTP` `alimiter`, organizing exports into `subtitled/` (using the Hindi hook heading as the `.mp4` filename), optional `clean/`, and `caption_files/`.
   - See `prompt/pravachan/highlight_selection.md` for the 30–90s standalone Shorts curation rubric.

---

## Quick Usage

### Zero-Key CLI (`autoclip ingest`)

```bash
autoclip ingest "G:\path\to\pravachan.mp4" --language hi --whisper-model large-v3-turbo --no-vad --glossary hindi_discourse
```

### Batch Pravachan CLI (`autoclip pravachan`)

```bash
# 1. Extract 16kHz mono WAVs with duration manifest
python -m backend.cli pravachan prepare-audio --source-dir "D:\Videos\Pravachan" --work-dir "D:\Outputs\Pravachan_Shorts"

# 2. Checkpointed Hindi ASR (large-v3-turbo, vad_filter=False, Santmat glossary)
python -m backend.cli pravachan transcribe --work-dir "D:\Outputs\Pravachan_Shorts" --whisper-model large-v3-turbo --device cuda

# 3. Lossless deblocked native cuts (with broken VCD header recovery)
python -m backend.cli pravachan cut --source-dir "D:\Videos\Pravachan" --work-dir "D:\Outputs\Pravachan_Shorts" --plan "D:\Outputs\Pravachan_Shorts\clip_plans\talk1.clips.json"

# 4. Optional 4x Real-ESRGAN upscaling (VRAM-safe for 4 GB GPUs)
python -m backend.cli pravachan upscale --work-dir "D:\Outputs\Pravachan_Shorts" --plan "D:\Outputs\Pravachan_Shorts\clip_plans\talk1.clips.json" --realesrgan-exe "D:\tools\realesrgan-ncnn-vulkan.exe"

# 5. Render 1080x1920 portrait Shorts (heading filenames, -14 LUFS, subtitled only)
python -m backend.cli pravachan render --work-dir "D:\Outputs\Pravachan_Shorts" --plan "D:\Outputs\Pravachan_Shorts\clip_plans\talk1.clips.json" --srt "D:\Outputs\Pravachan_Shorts\transcripts\talk1.hi.srt" --words-json "D:\Outputs\Pravachan_Shorts\transcripts\talk1.words.json" --no-clean
```

### Windows Non-C: Launcher (`scripts/launch_hindi_shorts.ps1`)

Keep HuggingFace weights, temp files, and AutoClip data off `C:` on Windows:

```powershell
.\scripts\launch_hindi_shorts.ps1 ingest -Source "D:\Videos\Pravachan\talk1.mp4" -CacheRoot "D:\autoclip_cache"
.\scripts\launch_hindi_shorts.ps1 transcribe -WorkDir "D:\Outputs\Pravachan_Shorts" -CacheRoot "D:\autoclip_cache"
.\scripts\launch_hindi_shorts.ps1 render -WorkDir "D:\Outputs\Pravachan_Shorts" -Plan "D:\Outputs\Pravachan_Shorts\clip_plans\talk1.clips.json" -Srt "D:\Outputs\Pravachan_Shorts\transcripts\talk1.hi.srt" -WordsJson "D:\Outputs\Pravachan_Shorts\transcripts\talk1.words.json" -NoClean -CacheRoot "D:\autoclip_cache"
```
