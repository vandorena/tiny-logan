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
- **Grown canvas** (backups in `data/render/main/backups/`, with old shots checked by sha256 after each step):
  - +5 rows east.
  - +4 columns south (to about 42.315) and +4 north (to about 42.412).
  - +1 row west (to about −71.10).
  - Result: 391 shots, 23 × 17, 47,104 × 34,816 px (1.64 GP). The manifest is now the canonical canvas, and `shots.py --grow L,R,T,B` only appends.
- **Offshore, Google has no photogrammetry.** About 1–2 km past the shore (most of the 5 east rows and Dorchester Bay), the tiles are flat, low-res base imagery:
  - a uniform purple-blue sea
  - darker rectangular patches with hard, blocky boundaries (south-west of Castle Island, around Thompson Island)
  - This makes polygon water pinning even more important. The model must never see these patch edges as content.
- Magenta mesh holes also appear in the south outer harbour (near Long Island).
