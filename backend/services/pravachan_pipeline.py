"""End-to-end Hindi & spiritual discourse ('Pravachan') Shorts pipeline for AutoClip.

Designed for low-resolution VCD/DVD archives and pause-heavy Hindi lectures:
1. Audio extraction with VCD/corrupt-container tolerance & duration manifest.
2. Checkpointed faster-whisper ASR (`large-v3-turbo`, `vad_filter=False`, confidence flagging).
3. Devanagari glossary + danda punctuation normalization synced across SRT, TXT, and word timings.
4. Lossless `hqdn3d` native cutting with automatic ffprobe stream validation and remux fallback.
5. Optional 4x Real-ESRGAN upscaling (`realesrgan-x4plus`, VRAM-safe `-g 0 -t 360 -j 1:1:2`).
6. Portrait 1080x1920 blurred-backdrop Shorts rendering with HarfBuzz Devanagari captions,
   2-pass `-14 LUFS` loudness normalization, NVENC/x264 fallback, and heading-based filenames.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Optional

from backend.services.studio.packaging_render import FONT_DIR
from backend.utils.ffmpeg_utils import get_ffmpeg_path, get_ffprobe_path
from backend.utils.hindi_glossary import (
    NON_SPEECH_ARTIFACT_RE,
    apply_glossary,
    load_glossary,
)
from backend.utils.speech_parts.types_and_audio import (
    HINDI_DISCOURSE_INITIAL_PROMPT,
    register_cuda_dll_paths,
)

SRT_TIME_RE = re.compile(
    r"^(\d{2}):(\d{2}):(\d{2}),(\d{3})\s+-->\s+(\d{2}):(\d{2}):(\d{2}),(\d{3})$"
)
VIDEO_SUFFIXES = frozenset({".mp4", ".mpg", ".mpeg", ".mkv", ".mov", ".avi"})


def hms_to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def sec_to_srt(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def sec_to_ass(sec: float) -> str:
    cs = max(0, int(round(sec * 100)))
    h, cs = divmod(cs, 360_000)
    m, cs = divmod(cs, 6_000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def sanitize_heading_filename(heading: str, fallback: str) -> str:
    """Sanitize a Hindi heading/question into a cross-platform safe filename stem."""
    cleaned = re.sub(r'[<>:"/\\|?*]', "", heading or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned if cleaned else fallback


def wrap_devanagari_words(text: str, max_chars_per_line: int = 24) -> str:
    """Wrap strictly on whitespace boundaries so Devanagari conjuncts/matras never split."""
    words = (text or "").split()
    lines: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for word in words:
        add = len(word) + (1 if cur else 0)
        if cur and cur_len + add > max_chars_per_line:
            lines.append(" ".join(cur))
            cur = [word]
            cur_len = len(word)
        else:
            cur.append(word)
            cur_len += add
    if cur:
        lines.append(" ".join(cur))
    return r"\N".join(lines[:3])


def prepare_audio_dir(source_dir: Path, work_dir: Path) -> list[dict[str, Any]]:
    """Extract 16kHz mono PCM WAV audio for every video in ``source_dir`` cleanly."""
    ffmpeg = get_ffmpeg_path()
    ffprobe = get_ffprobe_path()
    wav_dir = work_dir / "audio_wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []

    videos = sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES)
    for vid in videos:
        wav_path = wav_dir / f"{vid.stem}.wav"
        hdr_dur = 0.0
        try:
            probe = subprocess.run(
                [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(vid)],
                capture_output=True, text=True, check=False,
            )
            hdr_dur = float((probe.stdout or "0").strip() or 0.0)
        except ValueError:
            pass

        status = "OK"
        wav_dur = 0.0
        if not wav_path.is_file() or wav_path.stat().st_size <= 44:
            res = subprocess.run(
                [
                    ffmpeg, "-y", "-v", "error",
                    "-fflags", "+genpts+discardcorrupt",
                    "-i", str(vid),
                    "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                    str(wav_path),
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
            )
            if res.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size <= 44:
                wav_path.unlink(missing_ok=True)
                status = f"FAILED_EXTRACT (exit={res.returncode})"
        if status == "OK":
            with wave.open(str(wav_path), "rb") as wf:
                wav_dur = wf.getnframes() / float(wf.getframerate())
            if wav_dur < 10.0:
                status = "TOO_SHORT"
        manifest.append(
            {
                "file": vid.name,
                "path": str(vid),
                "size_mb": round(vid.stat().st_size / (1024 * 1024), 2),
                "header_duration_sec": round(hdr_dur, 2),
                "wav_duration_sec": round(wav_dur, 2),
                "wav_path": str(wav_path) if status == "OK" else None,
                "status": status,
            }
        )
    (work_dir / "audio_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def transcribe_wav(
    wav_path: Path,
    tx_dir: Path,
    stem: str,
    *,
    model_name: str = "large-v3-turbo",
    device: str = "cuda",
    compute_type: str = "int8_float16",
    initial_prompt: str = HINDI_DISCOURSE_INITIAL_PROMPT,
    glossary_name: Optional[str] = "hindi_discourse",
    model_instance: Any = None,
) -> Path:
    """Checkpoint-resumable Hindi ASR (``vad_filter=False``) + glossary normalization."""
    tx_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = tx_dir / ".checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = ckpt_dir / f"{stem}.segments.jsonl"

    if model_instance is None:
        if device in ("cuda", "auto"):
            register_cuda_dll_paths()
        from faster_whisper import WhisperModel

        try:
            model_instance = WhisperModel(model_name, device=device, compute_type=compute_type)
        except Exception:
            model_instance = WhisperModel(model_name, device="cpu", compute_type="int8")

    resume_offset = 0.0
    segs_raw: list[dict[str, Any]] = []
    if ckpt_file.is_file():
        for line in ckpt_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            segs_raw.append(item)
            resume_offset = max(resume_offset, float(item["end"]))

    if not segs_raw:
        seg_iter, _info = model_instance.transcribe(
            str(wav_path),
            language="hi",
            vad_filter=False,
            word_timestamps=True,
            initial_prompt=initial_prompt,
            condition_on_previous_text=True,
        )
        with ckpt_file.open("a", encoding="utf-8") as fh:
            for seg in seg_iter:
                text = (seg.text or "").strip()
                if not text or NON_SPEECH_ARTIFACT_RE.match(text) or float(seg.no_speech_prob) > 0.85:
                    continue
                rec = {
                    "start": round(float(seg.start), 3),
                    "end": round(float(seg.end), 3),
                    "text": text,
                    "avg_logprob": round(float(seg.avg_logprob), 4),
                    "no_speech_prob": round(float(seg.no_speech_prob), 4),
                    "words": [
                        {
                            "word": w.word,
                            "start": round(float(w.start), 3),
                            "end": round(float(w.end), 3),
                            "probability": round(float(w.probability), 4),
                        }
                        for w in (seg.words or [])
                    ],
                }
                segs_raw.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()

    glossary = load_glossary(glossary_name) if glossary_name else {}
    raw_lines: list[str] = []
    norm_lines: list[str] = []
    flagged_lines: list[str] = []
    txt_lines: list[str] = []
    conf_rows: list[dict[str, Any]] = []

    for idx, seg in enumerate(segs_raw, 1):
        timing = f"{sec_to_srt(seg['start'])} --> {sec_to_srt(seg['end'])}"
        raw_text = seg["text"]
        norm_text = apply_glossary(raw_text, glossary) if glossary else raw_text
        is_unclear = float(seg.get("avg_logprob", 0.0)) < -1.0 or float(seg.get("no_speech_prob", 0.0)) > 0.6
        flagged_text = f"⟨unclear⟩ {norm_text}" if is_unclear else norm_text

        raw_lines.append(f"{idx}\n{timing}\n{raw_text}\n")
        norm_lines.append(f"{idx}\n{timing}\n{norm_text}\n")
        flagged_lines.append(f"{idx}\n{timing}\n{flagged_text}\n")
        txt_lines.append(f"[{sec_to_srt(seg['start']).split(',')[0]}] {flagged_text}")
        conf_rows.append(
            {
                "index": idx,
                "start": seg["start"],
                "end": seg["end"],
                "avg_logprob": seg.get("avg_logprob", 0.0),
                "no_speech_prob": seg.get("no_speech_prob", 0.0),
                "unclear": is_unclear,
            }
        )
        if glossary:
            for w in seg.get("words", []):
                raw_w = str(w.get("word") or "")
                lead = " " if raw_w.startswith(" ") else ""
                w["word"] = lead + apply_glossary(raw_w.strip(), glossary)

    (tx_dir / f"{stem}.raw.srt").write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
    hi_srt = tx_dir / f"{stem}.hi.srt"
    hi_srt.write_text("\n".join(norm_lines) + "\n", encoding="utf-8")
    (tx_dir / f"{stem}.hi.flagged.srt").write_text("\n".join(flagged_lines) + "\n", encoding="utf-8")
    (tx_dir / f"{stem}.txt").write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    (tx_dir / f"{stem}.confidence.json").write_text(json.dumps(conf_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (tx_dir / f"{stem}.words.json").write_text(json.dumps(segs_raw, indent=2, ensure_ascii=False), encoding="utf-8")
    return hi_srt


def _probe_streams(media_path: Path) -> set[str]:
    ffprobe = get_ffprobe_path()
    out = subprocess.check_output(
        [ffprobe, "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(media_path)],
        text=True,
    )
    info = json.loads(out)
    return {s.get("codec_type") for s in info.get("streams", []) if s.get("codec_type")}


def cut_clip_lossless(source_video: Path, start_sec: float, end_sec: float, dst_mp4: Path) -> Path:
    """Cut a lossless hqdn3d-deblocked native segment with VCD broken-header remux fallback."""
    ffmpeg = get_ffmpeg_path()
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.5, float(end_sec) - float(start_sec))

    def _run_cut(input_path: Path) -> None:
        subprocess.run(
            [
                ffmpeg, "-y", "-v", "error",
                "-fflags", "+genpts+discardcorrupt",
                "-ss", f"{start_sec:.3f}",
                "-i", str(input_path),
                "-t", f"{dur:.3f}",
                "-vf", "hqdn3d=4:3:6:4.5,setsar=1",
                "-c:v", "libx264", "-qp", "0", "-preset", "fast",
                "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2",
                str(dst_mp4),
            ],
            check=True,
        )

    _run_cut(source_video)
    types = _probe_streams(dst_mp4)
    if "video" in types and "audio" in types:
        return dst_mp4

    # Fallback for corrupted VCD MP4/MPG containers whose PTS/stts duration ends before true stream length.
    with tempfile.TemporaryDirectory(prefix="autoclip_remux_") as td:
        tmp = Path(td)
        v_raw = tmp / "video.m1v"
        a_wav = tmp / "audio.wav"
        fixed_mkv = tmp / "fixed.mkv"
        remux_v = subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(source_video), "-map", "0:v:0", "-c:v", "copy", "-f", "mpeg1video", str(v_raw)],
            check=False,
        )
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(source_video), "-vn", "-acodec", "pcm_s16le", "-ar", "48000", "-ac", "2", str(a_wav)],
            check=True,
        )
        if remux_v.returncode == 0 and v_raw.is_file() and v_raw.stat().st_size > 10_000:
            subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-fflags", "+genpts", "-r", "25", "-i", str(v_raw), "-i", str(a_wav), "-c:v", "copy", "-c:a", "copy", str(fixed_mkv)],
                check=True,
            )
        else:
            subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-i", str(source_video), "-i", str(a_wav), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "copy", str(fixed_mkv)],
                check=True,
            )
        _run_cut(fixed_mkv)

    types = _probe_streams(dst_mp4)
    if "video" not in types or "audio" not in types:
        raise RuntimeError(f"Cut {dst_mp4.name} missing required streams even after remux (found {sorted(types)})")
    return dst_mp4


def upscale_clip_realesrgan(
    exe_path: Path,
    src_mp4: Path,
    dst_mp4: Path,
    *,
    model_name: str = "realesrgan-x4plus",
    tile_size: int = 360,
    threads: str = "1:1:2",
) -> Path:
    """4x Real-ESRGAN upscale using 4 GB VRAM-safe single-tile defaults."""
    if dst_mp4.is_file() and dst_mp4.stat().st_size > 10_000:
        return dst_mp4
    ffmpeg = get_ffmpeg_path()
    ffprobe = get_ffprobe_path()
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", str(src_mp4)],
        capture_output=True, text=True, check=True,
    )
    fps = (probe.stdout or "").strip() or "25/1"

    with tempfile.TemporaryDirectory(prefix="autoclip_esrgan_") as td:
        td_path = Path(td)
        in_frames = td_path / "in"
        out_frames = td_path / "out"
        in_frames.mkdir()
        out_frames.mkdir()

        subprocess.run([ffmpeg, "-y", "-v", "error", "-i", str(src_mp4), str(in_frames / "frame_%06d.png")], check=True)
        subprocess.run(
            [
                str(exe_path),
                "-i", str(in_frames),
                "-o", str(out_frames),
                "-m", str(exe_path.parent / "models"),
                "-n", model_name,
                "-s", "4",
                "-g", "0",
                "-t", str(tile_size),
                "-j", threads,
                "-f", "png",
            ],
            cwd=str(exe_path.parent),
            check=True,
        )
        tmp_out = dst_mp4.with_suffix(".tmp.mp4")
        subprocess.run(
            [
                ffmpeg, "-y", "-v", "error",
                "-framerate", fps,
                "-i", str(out_frames / "frame_%06d.png"),
                "-i", str(src_mp4),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-qp", "0", "-preset", "fast",
                "-c:a", "copy",
                str(tmp_out),
            ],
            check=True,
        )
        shutil.move(str(tmp_out), str(dst_mp4))
    return dst_mp4


def rebase_word_chunks(words_json: Path, clip_start: float, clip_end: float, *, max_words: int = 7, max_dur: float = 3.6) -> list[dict]:
    clip_dur = max(0.5, clip_end - clip_start)
    segs = json.loads(words_json.read_text(encoding="utf-8"))
    flat_words: list[dict] = []
    for seg in segs:
        for w in seg.get("words", []) or []:
            ws, we = float(w["start"]), float(w["end"])
            if we <= clip_start or ws >= clip_end:
                continue
            txt = (w.get("word") or w.get("text") or "").strip()
            if not txt:
                continue
            flat_words.append({"text": txt, "start": max(0.0, ws - clip_start), "end": min(clip_dur, we - clip_start)})
    if not flat_words:
        return []

    chunks: list[dict] = []
    buf: list[dict] = []
    for w in flat_words:
        if buf:
            gap = w["start"] - buf[-1]["end"]
            cur_dur = w["end"] - buf[0]["start"]
            ended = buf[-1]["text"].endswith(("।", "?", "!", ","))
            if len(buf) >= max_words or cur_dur > max_dur or gap > 0.7 or (ended and len(buf) >= 3):
                chunks.append({"start": buf[0]["start"], "end": max(buf[0]["start"] + 0.25, buf[-1]["end"]), "text": " ".join(x["text"] for x in buf)})
                buf = []
        buf.append(w)
    if buf:
        chunks.append({"start": buf[0]["start"], "end": max(buf[0]["start"] + 0.25, buf[-1]["end"]), "text": " ".join(x["text"] for x in buf)})
    for c in chunks:
        c["text"] = re.sub(r"\s+([।?!,.])", r"\1", c["text"])
    return chunks


def rebase_srt_cues(srt_path: Path, clip_start: float, clip_end: float) -> list[dict]:
    clip_dur = max(0.5, clip_end - clip_start)
    blocks = re.split(r"\r?\n\r?\n+", srt_path.read_text(encoding="utf-8").strip())
    out: list[dict] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 3:
            continue
        m = SRT_TIME_RE.match(lines[1])
        if not m:
            continue
        s = hms_to_sec(*m.groups()[:4])
        e = hms_to_sec(*m.groups()[4:])
        if e <= clip_start or s >= clip_end:
            continue
        loc_s = max(0.0, s - clip_start)
        loc_e = min(clip_dur, e - clip_start)
        if loc_e - loc_s >= 0.15:
            out.append({"start": loc_s, "end": loc_e, "text": " ".join(lines[2:])})
    return out


def measure_loudnorm(input_media: Path) -> dict[str, Any]:
    ffmpeg = get_ffmpeg_path()
    res = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostats", "-i", str(input_media), "-af", "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    m = re.search(r"\{\s*\"input_i\".*?\}", res.stderr, re.DOTALL)
    if not m:
        raise RuntimeError(f"Could not parse loudnorm JSON:\n{res.stderr[-400:]}")
    return json.loads(m.group(0))


def write_devanagari_ass(cues: list[dict], hook_hi: str, duration: float, ass_path: Path) -> None:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: HindiSub,Noto Sans Devanagari,58,&H00FFFFFF,&H000000FF,&H00000000,&HB0000000,1,0,0,0,100,100,0,0,3,10,0,2,80,80,300,1
Style: HookTop,Noto Sans Devanagari,64,&H0012E3FF,&H000000FF,&H00000000,&HC0000000,1,0,0,0,100,100,0,0,3,12,0,8,80,80,210,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    if (hook_hi or "").strip():
        events.append(f"Dialogue: 1,0:00:00.00,{sec_to_ass(min(duration, 6.0))},HookTop,,0,0,0,,{wrap_devanagari_words(hook_hi, 22)}")
    for c in cues:
        events.append(f"Dialogue: 0,{sec_to_ass(c['start'])},{sec_to_ass(c['end'])},HindiSub,,0,0,0,,{wrap_devanagari_words(c['text'], 24)}")
    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def render_portrait_short(
    cut_video: Path,
    cues: list[dict],
    hook_hi: str,
    clip_dur: float,
    out_dir: Path,
    clip_id: str,
    *,
    is_upscaled: bool = False,
    render_clean: bool = True,
    use_hook_name: bool = True,
    prefer_nvenc: bool = True,
) -> dict[str, Any]:
    """Render 1080x1920 blurred-backdrop Shorts with HarfBuzz Devanagari captions & 2-pass loudnorm."""
    ffmpeg = get_ffmpeg_path()
    sub_dir = out_dir / "subtitled"
    cln_dir = out_dir / "clean"
    cap_dir = out_dir / "caption_files"
    sub_dir.mkdir(parents=True, exist_ok=True)
    cap_dir.mkdir(parents=True, exist_ok=True)
    if render_clean:
        cln_dir.mkdir(parents=True, exist_ok=True)

    srt_out = cap_dir / f"{clip_id}.srt"
    ass_out = cap_dir / f"{clip_id}.ass"
    sub_stem = sanitize_heading_filename(hook_hi, f"{clip_id}_sub") if use_hook_name else f"{clip_id}_sub"
    sub_mp4 = sub_dir / f"{sub_stem}.mp4"
    clean_mp4 = cln_dir / f"{clip_id}_clean.mp4"

    srt_text = "\n".join(f"{i}\n{sec_to_srt(c['start'])} --> {sec_to_srt(c['end'])}\n{c['text']}\n" for i, c in enumerate(cues, 1))
    srt_out.write_text(srt_text + "\n", encoding="utf-8")
    write_devanagari_ass(cues, hook_hi, clip_dur, ass_out)

    ln = measure_loudnorm(cut_video)
    af = (
        f"loudnorm=I=-14:TP=-1.5:LRA=11:"
        f"measured_I={ln['input_i']}:measured_TP={ln['input_tp']}:"
        f"measured_LRA={ln['input_lra']}:measured_thresh={ln['input_thresh']}:"
        f"offset={ln['target_offset']}:linear=true,"
        f"alimiter=limit=-1.5dB"
    )
    fg_scale = "scale=1080:-2:flags=lanczos" if is_upscaled else "hqdn3d=3:2:4:3,scale=1080:-2:flags=lanczos,unsharp=5:5:0.7:3:3:0.2"
    base_vf = (
        "[0:v]split=2[bg][fg];"
        "[bg]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,gblur=sigma=20:steps=3,eq=brightness=-0.14[bgb];"
        f"[fg]{fg_scale}[fgs];"
        "[bgb][fgs]overlay=(W-w)/2:(H-h)/2,setsar=1[comp]"
    )
    ass_esc = str(ass_out.resolve()).replace("\\", "/").replace(":", "\\:")
    fonts_esc = str(FONT_DIR.resolve()).replace("\\", "/").replace(":", "\\:")
    sub_vf = f"{base_vf};[comp]ass='{ass_esc}':fontsdir='{fonts_esc}',format=yuv420p[vout]"
    clean_vf = f"{base_vf};[comp]format=yuv420p[vout]"

    targets = [(sub_mp4, sub_vf)]
    if render_clean:
        targets.append((clean_mp4, clean_vf))

    v_codecs = [["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "20"]] if prefer_nvenc else []
    v_codecs.append(["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"])

    for dst, vf in targets:
        for idx, codec_args in enumerate(v_codecs):
            res = subprocess.run(
                [
                    ffmpeg, "-y", "-v", "error",
                    "-i", str(cut_video),
                    "-filter_complex", vf,
                    "-map", "[vout]", "-map", "0:a:0",
                    "-af", af,
                    *codec_args, "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                    "-movflags", "+faststart",
                    str(dst),
                ],
                check=False,
            )
            if res.returncode == 0:
                break
            if idx == len(v_codecs) - 1:
                raise subprocess.CalledProcessError(res.returncode, "ffmpeg")

    return {"clip_id": clip_id, "sub_mp4": str(sub_mp4), "clean_mp4": str(clean_mp4) if render_clean else None, "srt": str(srt_out)}
