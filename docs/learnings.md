# Learnings

## Render (Day 1)
- Heading picked from three preview sheets (180–340°): **270°** shows the whole airfield in front and the full skyline across the harbour.
- At 270° the area of interest lines up with the screen axes: 27,594 × 19,914 px (0.55 GP), 165 shots of 2048 px.
- Headless Chromium on the M5 uses ANGLE Metal. Shots take 1.7–5 s at full detail. The whole map took about 10 min, through the Cesium ion free plan.
- The three.js camera matches `geo.py` to 0.0000 px on every probe.
- Height frames: median about −25 m ENU at sea level, as expected from the geoid offset of about −28 m.
- An invalid ion token produced an all-magenta frame that was first saved as "ok". Fix: a shot passes only if `tiles.root` loaded and no load-error fired, setup errors included.
- **Mesh holes in open water**: magenta horizontal dashes in the outer harbour (bottom-left shots `-008_+001`, `-004_+002`, `-008..-005_+003`, up to 2.4% of a frame). These need filling in `clean_render` (water colour, sea-level height) before the teacher and sampler see them. Otherwise the model will draw something in the gaps, as in London's light-blue triangle.
- **Tone step in the water**: Google imagery changes capture date along a line near Logan (dark inner harbour, light outer). Water pinning from polygons should flatten it. Check it in the drawn map.
