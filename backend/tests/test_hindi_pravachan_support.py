"""Regression and unit tests for Hindi ASR, Devanagari typography, glossary normalization, and Pravachan Shorts."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.cli_parts.parser import build_parser
from backend.services import pravachan_pipeline as pv
from backend.services import publish_export
from backend.services.studio import caption_layout, cover_design, title_art, titles
from backend.utils import hindi_glossary
from backend.utils.speech_recognizer import (
    HINDI_DISCOURSE_INITIAL_PROMPT,
    LanguageCode,
    SpeechRecognitionConfig,
)


def test_language_code_supports_hindi_and_vad_controls():
    assert LanguageCode.HINDI.value == "hi"
    assert LanguageCode("hi") is LanguageCode.HINDI
    cfg = SpeechRecognitionConfig(
        language="hi",
        model="large-v3-turbo",
        enable_vad=False,
        initial_prompt=HINDI_DISCOURSE_INITIAL_PROMPT,
    )
    assert cfg.language is LanguageCode.HINDI
    assert cfg.enable_vad is False
    assert "संतमत" in (cfg.initial_prompt or "")


def test_hindi_glossary_santmat_nukta_latin_and_punctuation():
    g = hindi_glossary.load_glossary("hindi_discourse")
    assert all(not k.startswith("_") for k in g)
    assert hindi_glossary.apply_glossary("सन्तमत और सतमत एक ही हैं", g) == "संतमत और संतमत एक ही हैं"
    assert hindi_glossary.apply_glossary("महर्षि मेही परमहंस जी", g) == "महर्षि मेहीं परमहंस जी"
    assert hindi_glossary.apply_glossary("स्वामी संत सेवी जी का घ्यान", g) == "स्वामी संतसेवी जी का ध्यान"
    assert hindi_glossary.apply_glossary("In Santmat we practice Surat Shabd Yoga", g) == "In संतमत we practice सुरत शब्द योग"
    # Nukta canonicalization preserves retroflex ड़/ढ़ in बड़ा/पढ़ना
    assert hindi_glossary.apply_glossary("ज़्यादा ज़रूरत और बड़ा ध्यान से पढ़ना", g) == "ज्यादा जरूरत और बड़ा ध्यान से पढ़ना"
    # Hindi period becomes danda while ellipses and English periods stay intact
    assert hindi_glossary.apply_glossary("गुरु की कृपा मिलती है .", g) == "गुरु की कृपा मिलती है।"
    assert hindi_glossary.apply_glossary("Wait v1.8 is here... और मन शांत है।", g) == "Wait v1.8 is here... और मन शांत है।"


def test_hindi_glossary_normalizes_srt_and_words_json(tmp_path):
    srt = tmp_path / "talk.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nसन्तमत और महर्षि मेही .\n\n"
        "2\n00:00:04,000 --> 00:00:05,000\n[BLANK_AUDIO]\n",
        encoding="utf-8",
    )
    words = tmp_path / "talk.words.json"
    words.write_text(
        json.dumps([{"words": [{"word": " सन्तमत", "start": 1.0, "end": 1.5}]}], ensure_ascii=False),
        encoding="utf-8",
    )
    hindi_glossary.normalize_srt_file(srt, "hindi_discourse", words_json_path=words)
    assert "[BLANK_AUDIO]" not in srt.read_text(encoding="utf-8")
    assert "संतमत और महर्षि मेहीं।" in srt.read_text(encoding="utf-8")
    w_data = json.loads(words.read_text(encoding="utf-8"))
    assert w_data[0]["words"][0]["word"] == " संतमत"


def test_bundled_devanagari_fonts_and_cover_fallback():
    PIL = pytest.importorskip("PIL")
    from PIL import ImageFont

    font_path = publish_export.resolve_devanagari_font()
    assert font_path is not None and font_path.is_file()
    sample = "सच्चे संत की असली पहचान — ज्ञान, श्रद्धा, ध्यान"
    chosen = cover_design.font_for_text(sample)
    assert chosen != cover_design.FONT
    assert not cover_design.missing_glyphs(ImageFont.truetype(str(chosen), 32), sample)
    assert publish_export.cjk_font_family(font_path) == "Noto Sans Devanagari"
    assert publish_export.resolve_font_for_text("प्रवचन और ध्यान") == font_path
    assert title_art.font_for("ध्यान और भक्ति", 48) is not None
    assert titles.title_font("ध्यान और भक्ति", None) == font_path


def test_caption_layout_keeps_devanagari_akshara_clusters_intact():
    text = "श्रद्धा और आत्मज्ञान के बिना वास्तविक शांति नहीं मिलती है"
    lines = caption_layout.lines_for(text, 10)
    assert lines
    for line in lines:
        assert not line.startswith("\u094d")
        assert not line.endswith("\u094d")
        # Every resulting line begins on an independent character, never a combining matra/anusvara.
        assert not ("\u093e" <= line[0] <= "\u094f" or line[0] in "\u0901\u0902\u0903")


def test_pravachan_helpers_and_cli_flags(tmp_path):
    assert pv.sanitize_heading_filename("जब कोई गाली दे तो क्या करें?", "c01") == "जब कोई गाली दे तो क्या करें"
    assert pv.wrap_devanagari_words("संत देने के लिए जानते हैं", 14) == "संत देने के\\Nलिए जानते हैं"

    ass_file = tmp_path / "test.ass"
    pv.write_devanagari_ass([{"start": 0.5, "end": 2.5, "text": "क्षमा और श्रद्धा"}], "सच्चा सुख क्या है?", 30.0, ass_file)
    ass_txt = ass_file.read_text(encoding="utf-8")
    assert "Style: HindiSub,Noto Sans Devanagari" in ass_txt
    assert "सच्चा सुख क्या है?" in ass_txt

    parser = build_parser()
    ing_args = parser.parse_args(["ingest", "talk.mp4", "--language", "hi", "--whisper-model", "large-v3-turbo", "--no-vad", "--glossary", "hindi_discourse"])
    assert ing_args.language == "hi"
    assert ing_args.no_vad is True
    assert ing_args.glossary == "hindi_discourse"

    pv_args = parser.parse_args(["pravachan", "render", "--work-dir", str(tmp_path), "--plan", "p.json", "--srt", "s.srt", "--no-clean"])
    assert pv_args.action == "render"
    assert pv_args.no_clean is True
