"""MultiDiffusion over a region with Qwen-Image 2.1 Turbo + the gouache LoRA. Runs on Oscar, in the container,
from the ai-toolkit folder (slurm/sample.sbatch does all of this):

    python multidiffusion.py train/lora_sample.yaml
    env: TL_REGION  folder with render.png + windows.json (pipeline/sample/prep_region.py)
         TL_MULT    LoRA strength (default 1.5)
         TL_SOLO    1 = also paint grid A's windows one by one and paste them, the no-blending baseline for seams

How: ai-toolkit's trainer loads the model, the turbo adapter and our LoRA (pretrained_lora_path) exactly as for
the strength test. Its first sample call is replaced by this sampler, which exits before any training.
  - One noise canvas for the whole region (seed from windows.json), so overlapping windows see the same noise.
  - Each of the 8 turbo steps uses one window grid (A, B, A, ...). Every window predicts the velocity on its
    1024 px crop, from its own render crop (reference image) and caption. Predictions are averaged with tent
    weights (1 in the window centre, ~0 at its edge), then one Euler step moves the whole canvas.
  - The latent is saved after every step; a rerun resumes from the last saved step.
Writes <TL_REGION>/out/{latent_<step>.pt, out.png, solo.png, log.json}.

Full map (TL_BLOCKS=<dir with blocks.json>, from pipeline/sample/prep_blocks.py; slurm/sample_full.sbatch):
  Several jobs (one per GPU) share a queue in <dir>/state. Each job takes a block whose lower-phase neighbours are
  done, samples it over its core + margins (the finished neighbours' latents pinned in the margins, re-noised to
  each step with the same canvas noise, feathered over `ramp` px), saves the core latent and marks it done. When
  every block is done, the jobs decode the canvas in 4096 px tiles (each with a 256 px latent pad, cropped).
  A claim whose heartbeat is older than 30 min is taken over, so a killed job's block resumes from its last step.
  Writes <dir>/blocks/<id>/{latent_<step>.pt, core.pt, log.json} and <dir>/tiles/t_<ty>_<tx>.png.

Patch pass (TL_BLOCKS + TL_PATCH=<name>, from pipeline/sample/prep_patch.py; slurm/sample_patch.sbatch):
  One job re-samples <dir>/patches/<name>/: the free cells from noise with the patch's own render shots
  (patch.json "color", synced to <TL_ROOT>/<color>), every other cell pinned to the finished map with a ramp.
  After the last step the pin is applied once more at sigma 0, so pinned cells equal the map exactly and the
  whole region latent (patch.pt) can be laid over the map without a seam. Then it re-decodes the tiles the region
  touches into <dir>/patches/<name>/tiles/ (the map's own tiles are never overwritten).
  patch.json "base_layers" ([{region, latent}], latent relative to <dir>) are laid over the blocks first, so a
  patch can build on an earlier one (the north extension pins to the seam-fixed map). Free cells may lie outside
  every block (new canvas area); pinned ones may not.
"""

import json
import os
import runpy
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.getcwd())  # the ai-toolkit folder

from extensions_built_in.diffusion_models.qwen_image_2.src.pipeline import TURBO_SAMPLE_SIGMAS, run_transformer  # noqa: E402
from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess  # noqa: E402
from toolkit.accelerator import unwrap_model  # noqa: E402

VAE = 16  # pixels per latent cell


def log(*a):
    print("[md]", *a, flush=True)


def tent(n):
    """1D tent over n latent cells: ~1 in the middle, small but > 0 at the edges (canvas edges have one window)."""
    i = torch.arange(n, dtype=torch.float32) + 0.5
    return torch.clamp(1 - (i - n / 2).abs() / (n / 2), min=0.01)


def window_inputs(sd, render, win, size):
    """Prompt embeddings and reference latents for one window, built the way ai-toolkit's sampler builds them."""
    crop = render.crop((win["x"], win["y"], win["x"] + size, win["y"] + size))
    t = torch.from_numpy(np.asarray(crop, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    embeds = sd.encode_prompt(win["caption"], win["caption"], force_all=True,
                              control_images=[t.to(sd.device_torch, dtype=sd.torch_dtype)], target_size=(size, size))
    cond = sd._prepare_control_images(sd._normalize_control_images([[t]], 1), target_pixels=sd._target_pixels((size, size)))
    cond_latents, cond_shapes = sd.encode_condition_images(cond)
    return sd.pad_prompt_embeds(embeds), cond_latents, cond_shapes


def sigmas(sd):
    sch = sd.get_sample_scheduler()
    sch.set_timesteps(sigmas=np.array(TURBO_SAMPLE_SIGMAS, dtype=np.float32), device=sd.device_torch)
    s = [float(v) for v in sch.sigmas]
    if s[-1] != 0.0:
        s.append(0.0)
    return s


def velocity(sd, x, sigma, inputs):
    t = torch.full((1,), sigma, device=sd.device_torch, dtype=sd.torch_dtype)
    emb, cl, cs = inputs
    return run_transformer(sd.transformer, x.to(sd.device_torch, sd.torch_dtype), t, *emb,
                           condition_latents=cl, condition_shapes=cs).float()


def to_dev(inputs, dev):
    (emb, mask, slots), cl, cs = inputs
    return (emb.to(dev), mask.to(dev), slots.to(dev)), (None if cl is None else cl.to(dev)), cs


def to_cpu(inputs):
    (emb, mask, slots), cl, cs = inputs
    return (emb.cpu(), mask.cpu(), slots.cpu()), (None if cl is None else cl.cpu()), cs


def denoise(sd, grids, x, start, sig, weight, ckpt, pin=None, beat=None, tag=""):
    """The MultiDiffusion loop. grids: per grid a list of (x, y, inputs) in region px. pin = (m, x0, noise): cells
    with m > 0 are pulled to the finished latent x0, re-noised to the current sigma. Saves x after every step."""
    dev, n = x.device, weight.shape[-1]
    H, W = x.shape[-2:]
    timing = []
    for i in range(start, len(sig) - 1):
        t1 = time.time()
        if pin is not None:
            m, x0, noise = pin
            x = m * ((1 - sig[i]) * x0 + sig[i] * noise) + (1 - m) * x
        grid = grids[i % 2]
        acc, wsum = torch.zeros_like(x), torch.zeros((1, 1, H, W), device=dev)
        for wx, wy, inp in grid:
            ly, lx = wy // VAE, wx // VAE
            v = velocity(sd, x[:, :, ly:ly + n, lx:lx + n], sig[i], to_dev(inp, dev))
            acc[:, :, ly:ly + n, lx:lx + n] += v * weight
            wsum[:, :, ly:ly + n, lx:lx + n] += weight
        # cells no window covers (a patch only has windows near its free cells) keep x: 0/0 would be NaN
        x = x + (sig[i + 1] - sig[i]) * (acc / wsum.clamp_min(1e-8))
        if not torch.isfinite(x).all():
            raise RuntimeError(f"{tag}step {i + 1}: latent has NaN/inf, stopping")
        torch.save(x.cpu(), f"{ckpt}/latent_{i + 1}.pt")
        timing.append(round(time.time() - t1, 1))
        log(f"{tag}step {i + 1}/{len(sig) - 1}  grid {'AB'[i % 2]}  {len(grid)} windows  {timing[-1]}s")
        if beat:
            beat()
    return x, timing


def resume(ckpt):
    done = sorted(int(f[7:-3]) for f in os.listdir(ckpt) if f.startswith("latent_") and f.endswith(".pt"))
    return (torch.load(f"{ckpt}/latent_{done[-1]}.pt"), done[-1]) if done else (None, 0)


def decode_region(sd, x):
    """Decode a region latent; above TILE px, in TILE px tiles with a PAD-cell latent pad (cropped), as the full map."""
    Hc, Wc = x.shape[-2:]
    T = TILE // VAE
    if max(Hc, Wc) <= T:
        return sd.decode_to_images(x.to(sd.torch_dtype))[0]
    img = Image.new("RGB", (Wc * VAE, Hc * VAE))
    for ty in range(-(-Hc // T)):
        for tx in range(-(-Wc // T)):
            x1, y1 = max(tx * T - PAD, 0), max(ty * T - PAD, 0)
            x2, y2 = min(tx * T + T + PAD, Wc), min(ty * T + T + PAD, Hc)
            t = sd.decode_to_images(x[:, :, y1:y2, x1:x2].to(sd.torch_dtype))[0]
            l, u = (tx * T - x1) * VAE, (ty * T - y1) * VAE
            img.paste(t.crop((l, u, l + min(T, Wc - tx * T) * VAE, u + min(T, Hc - ty * T) * VAE)), (tx * TILE, ty * TILE))
    return img


def multidiffusion(sd, region):
    meta = json.loads(open(f"{region}/windows.json").read())
    render = Image.open(f"{region}/render.png").convert("RGB")
    out = f"{region}/out"
    os.makedirs(out, exist_ok=True)
    size, n = meta["win"], meta["win"] // VAE
    H, W = meta["h"] // VAE, meta["w"] // VAE
    dev = sd.device_torch
    sig = sigmas(sd)
    log("sigmas", [round(s, 4) for s in sig])

    t0 = time.time()
    inputs = {w["id"]: to_cpu(window_inputs(sd, render, w, size)) for g in meta["grids"] for w in g}
    log(f"encoded {len(inputs)} windows in {time.time() - t0:.0f}s")
    weight = (tent(n)[:, None] * tent(n)[None, :]).to(dev)

    steps = len(sig) - 1
    x, start = resume(out)
    if x is not None:
        x = x.to(dev)
        log(f"resuming after step {start}")
    else:
        g = torch.Generator("cpu").manual_seed(meta["seed"])
        x, start = torch.randn((1, sd.transformer.config.in_channels, H, W), generator=g).to(dev), 0
    grids = [[(w["x"], w["y"], inputs[w["id"]]) for w in g] for g in meta["grids"]]
    x, timing = denoise(sd, grids, x, start, sig, weight, out)

    t1 = time.time()
    decode_region(sd, x).save(f"{out}/out.png")
    log(f"decoded in {time.time() - t1:.0f}s -> {out}/out.png")
    info = dict(steps=steps, sigmas=sig, step_seconds=timing, windows=len(inputs), lora=os.environ.get("TL_LORA"),
                mult=float(os.environ.get("TL_MULT", "1.5")), gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu")

    if os.environ.get("TL_SOLO") == "1":  # baseline: each grid-A window alone, pasted in order (hard seams)
        t1 = time.time()
        solo = Image.new("RGB", (meta["w"], meta["h"]))
        g = torch.Generator("cpu").manual_seed(meta["seed"])
        noise = torch.randn((1, sd.transformer.config.in_channels, H, W), generator=g).to(dev)
        for w in meta["grids"][0]:
            ly, lx = w["y"] // VAE, w["x"] // VAE
            xs = noise[:, :, ly:ly + n, lx:lx + n].clone()
            for i in range(steps):
                xs = xs + (sig[i + 1] - sig[i]) * velocity(sd, xs, sig[i], to_dev(inputs[w["id"]], dev))
            solo.paste(sd.decode_to_images(xs.to(sd.torch_dtype))[0], (w["x"], w["y"]))
        solo.save(f"{out}/solo.png")
        info["solo_seconds"] = round(time.time() - t1)
        log(f"solo baseline in {info['solo_seconds']}s -> {out}/solo.png")
    open(f"{out}/log.json", "w").write(json.dumps(info, indent=1))


# ---------------------------------------------------------------- full map: blocks, queue, tiles
STALE_S, TILE, PAD = 30 * 60, 4096, 16  # claim timeout; decode tile px; decode pad in latent cells


def region_noise(seed, cx, cy, h, w, c):
    """Canvas noise for cells [cy, cy + h) x [cx, cx + w): built from 64-cell tiles with their own seeds, so any
    region of the canvas gets the same noise in the same place."""
    out = torch.empty((1, c, h, w))
    for ty in range(cy // 64, (cy + h - 1) // 64 + 1):
        for tx in range(cx // 64, (cx + w - 1) // 64 + 1):
            g = torch.Generator("cpu").manual_seed(seed * 1_000_003 + ty * 1_009 + tx)
            t = torch.randn((1, c, 64, 64), generator=g)
            y1, x1 = max(ty * 64, cy), max(tx * 64, cx)
            y2, x2 = min(ty * 64 + 64, cy + h), min(tx * 64 + 64, cx + w)
            out[:, :, y1 - cy:y2 - cy, x1 - cx:x2 - cx] = t[:, :, y1 - ty * 64:y2 - ty * 64, x1 - tx * 64:x2 - tx * 64]
    return out


def render_region(root, meta, x, y, w, h, overlay=None):
    """Cleaned render for canvas-relative px (x, y, w, h), from the 2048 px shots in <root>/data/render/color
    (or, where it has the shot, the `overlay` folder)."""
    S, cx0, cy0 = meta["shot"], meta["canvas"]["x0"], meta["canvas"]["y0"]
    X, Y = cx0 + x, cy0 + y
    out = Image.new("RGB", (w, h))
    for sy in range((Y // S) * S, Y + h, S):
        for sx in range((X // S) * S, X + w, S):
            p = f"{root}/data/render/color/{sx // S:+04d}_{sy // S:+04d}.png"
            if overlay and os.path.exists(f"{overlay}/{sx // S:+04d}_{sy // S:+04d}.png"):
                p = f"{overlay}/{sx // S:+04d}_{sy // S:+04d}.png"
            if os.path.exists(p):
                out.paste(Image.open(p).convert("RGB"), (sx - X, sy - Y))
    return out


def assemble(base, meta, cx, cy, w, h, c, patches=()):
    """Finished core latents over cells (cx, cy, w, h), then any patches [(region px, latent)] laid over them;
    returns (latent, mask of filled cells)."""
    x0, m = torch.zeros((1, c, h, w)), torch.zeros((1, 1, h, w))
    for b in meta["blocks"]:
        bx, by, bw, bh = (v // VAE for v in b["core"])
        x1, y1, x2, y2 = max(bx, cx), max(by, cy), min(bx + bw, cx + w), min(by + bh, cy + h)
        if x1 >= x2 or y1 >= y2 or not os.path.exists(f"{base}/state/done/{b['id']}"):
            continue
        core = torch.load(f"{base}/blocks/{b['id']}/core.pt")
        x0[:, :, y1 - cy:y2 - cy, x1 - cx:x2 - cx] = core[:, :, y1 - by:y2 - by, x1 - bx:x2 - bx]
        m[:, :, y1 - cy:y2 - cy, x1 - cx:x2 - cx] = 1
    for (px, py, pw, ph), lat in patches:
        bx, by, bw, bh = px // VAE, py // VAE, pw // VAE, ph // VAE
        x1, y1, x2, y2 = max(bx, cx), max(by, cy), min(bx + bw, cx + w), min(by + bh, cy + h)
        if x1 < x2 and y1 < y2:
            x0[:, :, y1 - cy:y2 - cy, x1 - cx:x2 - cx] = lat[:, :, y1 - by:y2 - by, x1 - bx:x2 - bx]
            m[:, :, y1 - cy:y2 - cy, x1 - cx:x2 - cx] = 1
    return x0, m


def feather(m, cells):
    """Pinned weight: 0 at the free cells, rising to 1 over `cells` cells into the pinned area (Chebyshev)."""
    free, r = 1 - m, torch.zeros_like(m)
    for _ in range(cells):
        r += 1 - free
        free = torch.nn.functional.max_pool2d(free, 3, 1, 1)
    return m * r / cells


class Queue:
    """Claims are directories (mkdir is atomic on the shared filesystem); done markers are files."""

    def __init__(self, base):
        self.base, self.me = base, os.environ.get("SLURM_JOB_ID", str(os.getpid()))
        for d in ("claims", "done"):
            os.makedirs(f"{base}/state/{d}", exist_ok=True)

    def done(self, key):
        return os.path.exists(f"{self.base}/state/done/{key}")

    def claim(self, key):
        d = f"{self.base}/state/claims/{key}"
        try:
            os.mkdir(d)
        except FileExistsError:
            hb = f"{d}/heartbeat"
            age = time.time() - os.path.getmtime(hb if os.path.exists(hb) else d)
            if age < STALE_S:
                return False
            try:  # stale: take it over (rename is atomic, so only one job wins)
                os.rename(d, f"{d}.stale.{int(time.time())}.{self.me}")
                os.mkdir(d)
            except OSError:
                return False
            log(f"took over stale claim {key} ({age / 60:.0f} min old)")
        open(f"{d}/owner", "w").write(self.me)
        self.beat(key)
        return True

    def beat(self, key):
        open(f"{self.base}/state/claims/{key}/heartbeat", "w").write(str(time.time()))

    def finish(self, key):
        tmp = f"{self.base}/state/done/.{key}.{self.me}"
        open(tmp, "w").write(self.me)
        os.replace(tmp, f"{self.base}/state/done/{key}")


def run_block(sd, root, base, meta, b, sig, weight, q):
    c = sd.transformer.config.in_channels
    dev = sd.device_torch
    ckpt = f"{base}/blocks/{b['id']}"
    os.makedirs(ckpt, exist_ok=True)
    rx, ry, rw, rh = b["region"]
    cx, cy, cw, ch = b["core"]
    H, W = rh // VAE, rw // VAE
    t0 = time.time()
    render = render_region(root, meta, rx, ry, rw, rh)
    size = meta["win"]
    grids = [[(w["x"], w["y"], to_cpu(window_inputs(sd, render, dict(x=w["x"], y=w["y"], caption=meta["captions"][w["c"]]),
                                                    size))) for w in g] for g in b["grids"]]
    enc = round(time.time() - t0)
    log(f"{b['id']}: encoded {sum(map(len, grids))} windows in {enc}s")
    noise = region_noise(meta["seed"], rx // VAE, ry // VAE, H, W, c)
    x0, m = assemble(base, meta, rx // VAE, ry // VAE, W, H, c)
    pinned = float(m.mean())
    pin = (feather(m, meta["ramp"] // VAE).to(dev), x0.to(dev), noise.to(dev)) if pinned > 0 else None
    x, start = resume(ckpt)
    if x is None:
        x = noise.clone()
    else:
        log(f"{b['id']}: resuming after step {start}")
    x, timing = denoise(sd, grids, x.to(dev), start, sig, weight, ckpt, pin, beat=lambda: q.beat(b["id"]),
                        tag=f"{b['id']} ")
    oy, ox = (cy - ry) // VAE, (cx - rx) // VAE
    core = x[:, :, oy:oy + ch // VAE, ox:ox + cw // VAE].cpu().contiguous()
    torch.save(core, f"{ckpt}/core.tmp")
    os.replace(f"{ckpt}/core.tmp", f"{ckpt}/core.pt")
    json.dump(dict(block=b["id"], phase=b["phase"], encode_s=enc, step_s=timing, pinned_share=round(pinned, 3),
                   windows=[len(g) for g in grids], job=q.me, gpu=torch.cuda.get_device_name()),
              open(f"{ckpt}/log.json", "w"), indent=1)
    q.finish(b["id"])
    for f in os.listdir(ckpt):  # step latents are only for resuming
        if f.startswith("latent_"):
            os.remove(f"{ckpt}/{f}")
    log(f"{b['id']}: done in {(time.time() - t0) / 60:.1f} min")


def decode_tile(sd, base, meta, ty, tx, patches=(), out=None):
    c = sd.transformer.config.in_channels
    Wc, Hc, T = meta["canvas"]["w"] // VAE, meta["canvas"]["h"] // VAE, TILE // VAE
    x1, y1 = max(tx * T - PAD, 0), max(ty * T - PAD, 0)
    x2, y2 = min(tx * T + T + PAD, Wc), min(ty * T + T + PAD, Hc)
    lat, m = assemble(base, meta, x1, y1, x2 - x1, y2 - y1, c, patches)
    assert float(m.min()) == 1.0, "decode before every block is done"
    img = sd.decode_to_images(lat.to(sd.device_torch, sd.torch_dtype))[0]
    l, t = (tx * T - x1) * VAE, (ty * T - y1) * VAE
    img = img.crop((l, t, l + min(TILE, (Wc - tx * T) * VAE), t + min(TILE, (Hc - ty * T) * VAE)))
    out = out or f"{base}/tiles"
    os.makedirs(out, exist_ok=True)
    img.save(f"{out}/.t_{ty:02d}_{tx:02d}.png")
    os.replace(f"{out}/.t_{ty:02d}_{tx:02d}.png", f"{out}/t_{ty:02d}_{tx:02d}.png")


def run_worker(sd, base):
    root = os.environ["TL_ROOT"]
    meta = json.loads(open(f"{base}/blocks.json").read())
    q, sig = Queue(base), sigmas(sd)
    n = meta["win"] // VAE
    weight = (tent(n)[:, None] * tent(n)[None, :]).to(sd.device_torch)
    blocks = {b["id"]: b for b in meta["blocks"]}
    T = TILE // VAE
    tiles = [(ty, tx) for ty in range(-(-meta["canvas"]["h"] // VAE // T)) for tx in range(-(-meta["canvas"]["w"] // VAE // T))]
    log(f"worker {q.me}: {len(blocks)} blocks, {len(tiles)} decode tiles, sigmas {[round(v, 4) for v in sig]}")
    waited = 0
    while True:
        todo = [b for b in blocks.values() if not q.done(b["id"])]
        if todo:
            ready = sorted((b for b in todo if all(q.done(a) for a in b["after"])), key=lambda b: (b["phase"], b["id"]))
            b = next((b for b in ready if q.claim(b["id"])), None)
            if b:
                log(f"{b['id']} (phase {b['phase']}): {len(blocks) - len(todo)}/{len(blocks)} blocks done")
                run_block(sd, root, base, meta, b, sig, weight, q)
                waited = 0
                continue
        else:
            left = [t for t in tiles if not q.done(f"tile_{t[0]:02d}_{t[1]:02d}")]
            if not left:
                break
            t = next((t for t in left if q.claim(f"tile_{t[0]:02d}_{t[1]:02d}")), None)
            if t:
                t1 = time.time()
                decode_tile(sd, base, meta, *t)
                q.finish(f"tile_{t[0]:02d}_{t[1]:02d}")
                log(f"tile {t}: {time.time() - t1:.0f}s, {len(tiles) - len(left) + 1}/{len(tiles)} tiles")
                continue
        if waited % 600 == 0:
            log("waiting for another job's blocks or tiles")
        time.sleep(60)
        waited += 60
    log("all blocks and tiles done")


def run_patch(sd, base, name):
    root = os.environ["TL_ROOT"]
    meta = json.loads(open(f"{base}/blocks.json").read())
    pdir = f"{base}/patches/{name}"
    P = json.loads(open(f"{pdir}/patch.json").read())
    sig, c, dev = sigmas(sd), sd.transformer.config.in_channels, sd.device_torch
    n = meta["win"] // VAE
    weight = (tent(n)[:, None] * tent(n)[None, :]).to(dev)
    rx, ry, rw, rh = P["region"]
    H, W = rh // VAE, rw // VAE
    free = torch.from_numpy(np.load(f"{pdir}/free.npy")).float()[None, None]
    assert free.shape[-2:] == (H, W), (free.shape, H, W)
    # base layers: finished patches laid over the blocks first (e.g. the seam-fixed map), region in this canvas's px
    layers = [(tuple(L["region"]), torch.load(f"{base}/{L['latent']}")) for L in P.get("base_layers", [])]
    x0, m = assemble(base, meta, rx // VAE, ry // VAE, W, H, c, layers)
    # every pinned cell must be filled; free cells may be empty (new canvas area, e.g. an extension)
    assert float((m + free).min()) >= 1.0, "patch before every block is done"
    pw = feather(1 - free, P["ramp"] // VAE)  # pin weight: 0 on free cells, ramping to 1 into the pinned side
    noise = region_noise(meta["seed"], rx // VAE, ry // VAE, H, W, c)
    log(f"patch {name}: region {rx},{ry} {rw}x{rh}, free {float(free.mean()):.0%}, "
        f"windows {len(P['grids'][0])}+{len(P['grids'][1])}")
    ckpt = f"{pdir}/steps"
    os.makedirs(ckpt, exist_ok=True)
    timing = []
    if not os.path.exists(f"{pdir}/patch.pt"):
        t0 = time.time()
        render = render_region(root, meta, rx, ry, rw, rh, overlay=f"{root}/{P['color']}")
        grids = [[(w["x"], w["y"], to_cpu(window_inputs(sd, render, dict(x=w["x"], y=w["y"], caption=P["captions"][w["c"]]),
                                                        meta["win"]))) for w in g] for g in P["grids"]]
        log(f"patch {name}: encoded {sum(map(len, grids))} windows in {time.time() - t0:.0f}s")
        x, start = resume(ckpt)
        x = noise.clone() if x is None else x
        if start:
            log(f"patch {name}: resuming after step {start}")
        x, timing = denoise(sd, grids, x.to(dev), start, sig, weight, ckpt, (pw.to(dev), x0.to(dev), noise.to(dev)),
                            tag=f"{name} ")
        x = (pw.to(dev) * x0.to(dev) + (1 - pw.to(dev)) * x).cpu()  # pinned cells = the map, exactly
        torch.save(x, f"{pdir}/patch.tmp")
        os.replace(f"{pdir}/patch.tmp", f"{pdir}/patch.pt")
        for f in os.listdir(ckpt):
            os.remove(f"{ckpt}/{f}")
        log(f"patch {name}: sampled in {(time.time() - t0) / 60:.1f} min, max change outside the ramp "
            f"{float(((x - x0).abs() * (pw >= 1)).max()):.2e}")
    patch = layers + [((rx, ry, rw, rh), torch.load(f"{pdir}/patch.pt"))]
    T = TILE
    tiles = [(ty, tx) for ty in range(ry // T, (ry + rh - 1) // T + 1) for tx in range(rx // T, (rx + rw - 1) // T + 1)]
    for i, (ty, tx) in enumerate(tiles):
        if os.path.exists(f"{pdir}/tiles/t_{ty:02d}_{tx:02d}.png"):
            continue
        t1 = time.time()
        decode_tile(sd, base, meta, ty, tx, patch, out=f"{pdir}/tiles")
        log(f"patch {name}: tile {(ty, tx)} {time.time() - t1:.0f}s, {i + 1}/{len(tiles)}")
    json.dump(dict(patch=name, step_s=timing, tiles=len(tiles), gpu=torch.cuda.get_device_name()),
              open(f"{pdir}/log.json", "w"), indent=1)


def md_sample(self, step=None, is_first=False):
    """Replaces the trainer's first sample call: same model state as generate_images, then MultiDiffusion."""
    sd = self.sd
    if sd.model_config.assistant_lora_path is not None:
        sd.assistant_lora.is_active = False  # the turbo training adapter is off when sampling
    net = unwrap_model(sd.network)
    net.eval()
    net.multiplier = float(os.environ.get("TL_MULT", "1.5"))
    sd.set_device_state_preset("generate")
    log(f"LoRA {os.environ.get('TL_LORA')} at x{net.multiplier}")
    with net, torch.no_grad():
        assert net.is_active
        if os.environ.get("TL_PATCH"):
            run_patch(sd, os.environ["TL_BLOCKS"], os.environ["TL_PATCH"])
        elif os.environ.get("TL_BLOCKS"):
            run_worker(sd, os.environ["TL_BLOCKS"])
        else:
            multidiffusion(sd, os.environ["TL_REGION"])
    log("done")
    os._exit(0)  # stop before the trainer's training step and save


BaseSDTrainProcess.sample = md_sample

if __name__ == "__main__":
    # ai-toolkit's own entry point (env setup, accelerator, job), with the patched class already imported
    sys.argv = ["run.py", sys.argv[1]]
    runpy.run_path("run.py", run_name="__main__")
