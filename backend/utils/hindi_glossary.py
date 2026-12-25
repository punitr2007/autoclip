"""Unicode-safe Hindi & spiritual discourse glossary normalization for SRTs and word timings."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

DEFAULT_GLOSSARY_PATH = Path(__file__).resolve().parents[1] / "presets" / "glossary_hi.json"
SRT_TIME_RE = re.compile(r"^\d{2}:\d{2}:\d{2},\d{3}\s+-->\s+\d{2}:\d{2}:\d{2},\d{3}$")
NON_SPEECH_ARTIFACT_RE = re.compile(
    r"^\s*(?:\[BLANK_AUDIO\]|\(silence\)|\(music\)|\[music\]|\[silence\])\s*$",
    re.IGNORECASE,
)


def load_glossary(preset_or_path: str | Path | None = None) -> dict[str, Any]:
    """Load the bundled ``hindi_discourse`` glossary or a custom JSON glossary file."""
    if not preset_or_path or str(preset_or_path).strip().lower() in ("hindi_discourse", "santmat", "default", "hi"):
        path = DEFAULT_GLOSSARY_PATH
    else:
        path = Path(preset_or_path).expanduser().resolve()
    return json.loads(path.read_text(encoding="utf-8"))


def apply_glossary(text: str, glossary: dict[str, Any] | None = None) -> str:
    """Normalize Devanagari vocabulary, nukta variants, Latin fallbacks, and Hindi dandas.

    Uses Devanagari Unicode boundaries ``(?<![\\u0900-\\u097F])...(?![\\u0900-\\u097F])`` because
    Python's ``\\b`` treats combining vowel signs/anusvara differently across scripts.
    """
    if not text:
        return ""
    if glossary is None:
        glossary = load_glossary()

    latin_map = glossary.get("latin_to_devanagari", {})
    if latin_map:
        lookup = {k.lower(): v for k, v in latin_map.items()}
        pattern = re.compile(
            r"\b(?:" + "|".join(re.escape(k) for k in sorted(latin_map, key=len, reverse=True)) + r")\b",
            re.IGNORECASE,
        )
        text = pattern.sub(lambda m: lookup[m.group(0).lower()], text)

    exact_map = glossary.get("exact_replacements", {})
    if exact_map:
        pattern = re.compile(
            r"(?<![\u0900-\u097F])(?:"
            + "|".join(re.escape(k) for k in sorted(exact_map, key=len, reverse=True))
            + r")(?![\u0900-\u097F])"
        )
        text = pattern.sub(lambda m: exact_map[m.group(0)], text)

    for rule in glossary.get("regex_replacements", []):
        text = re.sub(rule["pattern"], rule["replacement"], text)

    nukta_map = glossary.get("nukta_policy", {}).get("replacements", {})
    if nukta_map:
        pattern = re.compile(
            r"(?<![\u0900-\u097F])(?:"
            + "|".join(re.escape(k) for k in sorted(nukta_map, key=len, reverse=True))
            + r")(?![\u0900-\u097F])"
        )
        text = pattern.sub(lambda m: nukta_map[m.group(0)], text)

    punc = glossary.get("punctuation_rules", {})
    if punc.get("strip_space_before_terminator"):
        text = re.sub(r"[ \t]+([।?!,.])", r"\1", text)
    if punc.get("hindi_period_to_danda"):
        text = re.sub(r"([\u0900-\u097F])\.(?!\.)", r"\1।", text)

    return text


def normalize_srt_text(srt_text: str, glossary: dict[str, Any] | None = None) -> str:
    """Apply ``apply_glossary`` cue-by-cue to an SRT string while preserving timestamps."""
    glossary = glossary or load_glossary()
    blocks = re.split(r"\r?\n\r?\n+", (srt_text or "").strip())
    out_blocks: list[str] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) >= 3 and SRT_TIME_RE.match(lines[1]):
            fixed = apply_glossary(" ".join(lines[2:]), glossary)
            if fixed.strip() and not NON_SPEECH_ARTIFACT_RE.match(fixed):
                out_blocks.append(f"{lines[0]}\n{lines[1]}\n{fixed}\n")
        elif lines:
            out_blocks.append("\n".join(lines) + "\n")
    return "\n".join(out_blocks) + ("\n" if out_blocks else "")


def normalize_srt_file(
    srt_path: Path,
    glossary_or_path: str | Path | dict[str, Any] | None = None,
    *,
    words_json_path: Path | None = None,
) -> Path:
    """Normalize an SRT file in-place (and matching word-timing sidecar if present)."""
    glossary = (
        glossary_or_path
        if isinstance(glossary_or_path, dict)
        else load_glossary(glossary_or_path)
    )
    normalized = normalize_srt_text(srt_path.read_text(encoding="utf-8"), glossary)
    srt_path.write_text(normalized, encoding="utf-8")

    if words_json_path and words_json_path.is_file():
        data = json.loads(words_json_path.read_text(encoding="utf-8"))
        segments = data.get("segments") if isinstance(data, dict) else data
        if isinstance(segments, list):
            for seg in segments:
                if not isinstance(seg, dict):
                    continue
                for w in seg.get("words", []) or []:
                    key = "text" if "text" in w else "word"
                    raw = str(w.get(key) or "")
                    lead = " " if raw.startswith(" ") else ""
                    w[key] = lead + apply_glossary(raw.strip(), glossary)
            words_json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return srt_path
