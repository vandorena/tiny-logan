# Decisions

## 2026-12-01: Teacher = Nano Banana 2.1, gouache style
- Bake-off: 11 frames x {pixel, gouache, vector} x {gemini-3-pro-image, gemini-nano-banana-2.1}, $5.53. Grid in `data/preview/bakeoff/`.
- The user picked **2.1 gouache**. It is the most faithful (fewest inventions, safest water) and cheapest ($0.0336 per image, about $10–12 for the full set, half that with batch).
- Risk: it barely restyles, so photogrammetry flaws (melted edges, water tone steps, offshore patches) may carry into the map. Round 2 tests the same prompt against a slightly more painterly variant on about 20 unseen frames (about $1.35, needs approval).
- GPT Image dropped: the user has no OpenAI access.

## 2026-12-01: Teacher prompt = gouache A, run in batch mode
- Round 2 (20 random frames, $1.34): A is crisper and B is looser. The user picked **A**, the original gouache prompt, for the full set, run through the Gemini Batch API ($0.0168 per image).
- Before the full run: add the unmapped Logan aprons to cleaning (an aircraft survived on a cargo apron) and add a text check (real building signs come through as half-legible text).
- The 11 bake-off and 20 round-2 frames already have A outputs and are reused.

## 2026-12-01: Real text in teacher output is OK
- User: real signs copied faithfully (right orientation, pixel-true, e.g. "BC HIGH") are fine.
- The text check now rejects only **invented or garbled** text. An output word passes if OCR finds similar text (similarity ≥ 0.7) within 12 px of the same spot in the input.
- The retry prompt now says to copy existing lettering exactly or leave it blank, and never to add or alter letters.
- Result: 6 of 322 rejected (5 garbled airfield text, 1 boat shift), down from 11.
