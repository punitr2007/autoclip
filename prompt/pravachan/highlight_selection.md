# Hindi Spiritual Discourse ('Pravachan') Shorts Selection Rubric

Target: **30–90 second standalone portrait clips (1080×1920)** optimized for YouTube Shorts, Instagram Reels, and WhatsApp shares.

## 1. Hard Rejection Gates (Any Failure = Skip)

1. **Length bounds:** Must be **30.0s to 90.0s** (never split mid-sentence).
2. **Clean boundaries:** Must open on a complete sentence-initial word and close on a finished thought (`।`, `?`, `!`, excluding `..`/`...` ellipses).
3. **Zero unanchored deictics:** Reject clips starting with unresolved pronouns or back-references such as `"उन्होंने कहा"`, `"जैसा कि पहले बताया"`, `"इस विषय में"`, `"और फिर"`, or `"उसने किया"` without naming who/what inside the clip.
4. **Zero `⟨unclear⟩` cues:** Reject any interval containing low-confidence flagged segments (`avg_logprob < -1.0` or `no_speech_prob > 0.6`).
5. **Non-overlapping intervals:** Selected `[start_sec, end_sec)` spans per talk must be pairwise disjoint.
6. **Non-discourse filter:** Skip pure bhajan singing, instrumental aarti, or repeated/duplicate VCD tracks (`transcript`-verified).

## 2. Scoring (Auto: 0–20 across 4 criteria)

- **Spoken Hook (1–5):** Does the opening 3 seconds grab attention directly from spoken speech?
- **Standalone Clarity (1–5):** Can a viewer with zero prior context understand the teaching?
- **Payoff / Teaching Punchline (1–5):** Does it conclude on a memorable insight, parable twist, or actionable truth?
- **Captionability (1–5):** Crisp pacing without rushed muddled phrasing.
- **Doctrinal Fidelity (`null` in auto mode):** Reserved for human review with tradition familiarity.

**Threshold:** `>= 18 / 20` (top **4–8** per 1-hour talk). Lower to `>= 15` with `LOW_YIELD` tag if fewer than 3 pass.

## 3. Preferred Archetypes (Priority Order)

1. `universal_life_truth` — Mind control, humility, karma, selfless living.
2. `short_parable` — Crisp story/analogy (e.g., wall clock vs wristwatch, musk deer, seed/harvest, king & boy ascetic).
3. `qa_resolution` — Clear question asked and answered cleanly.
4. `meditation_essence` — Inner light/sound guidance grounded in common experience.

## 4. Schema Fields

- `hook_hi`: Editorially crafted Hindi question/heading shown at top of frame and used for the subtitled output filename.
- `quote_hi`: **Verbatim substring** from the normalized `.hi.srt` (no paraphrasing).
- `source_srt_sha256`: Exact SHA-256 of the source `.hi.srt` for auditability.
