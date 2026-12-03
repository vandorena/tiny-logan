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
    inputs = {w["id"]: window_inputs(sd, render, w, size) for g in meta["grids"] for w in g}
    log(f"encoded {len(inputs)} windows in {time.time() - t0:.0f}s")
    weight = (tent(n)[:, None] * tent(n)[None, :]).to(dev)

    steps = len(sig) - 1
    done = sorted(int(f[7:-3]) for f in os.listdir(out) if f.startswith("latent_") and f.endswith(".pt"))
    if done:
        x, start = torch.load(f"{out}/latent_{done[-1]}.pt").to(dev), done[-1]
        log(f"resuming after step {start}")
    else:
        g = torch.Generator("cpu").manual_seed(meta["seed"])
        x, start = torch.randn((1, sd.transformer.config.in_channels, H, W), generator=g).to(dev), 0
    timing = []
    for i in range(start, steps):
        t1 = time.time()
        grid = meta["grids"][i % 2]
        acc, wsum = torch.zeros_like(x), torch.zeros((1, 1, H, W), device=dev)
        for w in grid:
            ly, lx = w["y"] // VAE, w["x"] // VAE
            v = velocity(sd, x[:, :, ly:ly + n, lx:lx + n], sig[i], inputs[w["id"]])
            acc[:, :, ly:ly + n, lx:lx + n] += v * weight
            wsum[:, :, ly:ly + n, lx:lx + n] += weight
        x = x + (sig[i + 1] - sig[i]) * (acc / wsum)
        torch.save(x.cpu(), f"{out}/latent_{i + 1}.pt")
        timing.append(round(time.time() - t1, 1))
        log(f"step {i + 1}/{steps}  grid {'AB'[i % 2]}  {len(grid)} windows  {timing[-1]}s")

    t1 = time.time()
    sd.decode_to_images(x.to(sd.torch_dtype))[0].save(f"{out}/out.png")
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
                xs = xs + (sig[i + 1] - sig[i]) * velocity(sd, xs, sig[i], inputs[w["id"]])
            solo.paste(sd.decode_to_images(xs.to(sd.torch_dtype))[0], (w["x"], w["y"]))
        solo.save(f"{out}/solo.png")
        info["solo_seconds"] = round(time.time() - t1)
        log(f"solo baseline in {info['solo_seconds']}s -> {out}/solo.png")
    open(f"{out}/log.json", "w").write(json.dumps(info, indent=1))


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
        multidiffusion(sd, os.environ["TL_REGION"])
    log("done")
    os._exit(0)  # stop before the trainer's training step and save


BaseSDTrainProcess.sample = md_sample

if __name__ == "__main__":
    # ai-toolkit's own entry point (env setup, accelerator, job), with the patched class already imported
    sys.argv = ["run.py", sys.argv[1]]
    runpy.run_path("run.py", run_name="__main__")
