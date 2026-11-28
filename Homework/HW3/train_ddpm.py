"""
HW3: denoising diffusion probabilistic model (DDPM) on histopathology images, in PyTorch.

    # final model of the report (4000 epochs, 96 channels = 40.9M parameters, linear noise schedule, lr 2e-4 with cosine
    # decay, flips + rotations; FID 19.10 on 5000 images, 100 DDIM steps; the earlier 500 epoch, 64 channel model: FID 58.05)
    python train_ddpm.py --data histo128.npy --epochs 4000 --ch 96 --out_dir big_4k --ckpt_every 10 --keep_every 1000 --resume --eval_every 500
    python train_ddpm.py --dummy 256 --epochs 1 --batch_size 32 --n_eval 200 --out_dir smoke     # smoke test

Model and objective (Ho et al., 2020):
  forward process   q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I),   t = 1..T,  abar_t = prod_s (1 - beta_s)
  training loss     E_{x0, t, eps} || eps - eps_theta(sqrt(abar_t) x0 + sqrt(1-abar_t) eps, t) ||^2     (MSE, t uniform)
  sampling          DDIM (Song et al., 2021) on a subsequence of the T steps; eta = 1 gives DDPM-style ancestral noise.
The network is a U-Net (residual blocks, GroupNorm, SiLU, sinusoidal time embedding, self-attention at 16x16).
Weights are tracked with an exponential moving average (EMA); samples and metrics use the EMA weights.
FID and IS use pytorch-ignite as in the course blog (pooled 2048-d FID, plus ignite's default softmax FID).
Training can be stopped and resumed (--ckpt_every k --resume).
"""
import argparse
import copy
import json
import math
import os
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image


# ----------------------------------------------------------------------------
# U-Net
# ----------------------------------------------------------------------------
def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim, drop):
        super().__init__()
        self.n1 = nn.GroupNorm(32, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2 = nn.GroupNorm(32, cout)
        self.drop = nn.Dropout(drop)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x, t):
        h = self.c1(F.silu(self.n1(x))) + self.t(F.silu(t))[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return self.skip(x) + h


class Attn(nn.Module):
    def __init__(self, ch, heads=4):
        super().__init__()
        self.h = heads
        self.n = nn.GroupNorm(32, ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, self.h, C // self.h, H * W).permute(1, 0, 2, 4, 3)
        o = F.scaled_dot_product_attention(q, k, v)                       # (B, heads, HW, C/heads)
        return x + self.proj(o.permute(0, 1, 3, 2).reshape(B, C, H, W))


class Down(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


def _run(block, h, t):
    return block(h, t) if isinstance(block, ResBlock) else block(h)


class UNet(nn.Module):
    def __init__(self, ch=64, mult=(1, 2, 2, 4), nres=2, attn_res=(16,), drop=0.0, img=128):
        super().__init__()
        assert ch % 32 == 0, "base width must be a multiple of 32 (GroupNorm)"
        self.ch = ch
        tdim = ch * 4
        self.temb = nn.Sequential(nn.Linear(ch, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.conv_in = nn.Conv2d(3, ch, 3, padding=1)
        self.down = nn.ModuleList()
        chans, cur, res = [ch], ch, img
        for i, m in enumerate(mult):
            for _ in range(nres):
                blocks = [ResBlock(cur, ch * m, tdim, drop)]
                cur = ch * m
                if res in attn_res:
                    blocks.append(Attn(cur))
                self.down.append(nn.ModuleList(blocks))
                chans.append(cur)
            if i < len(mult) - 1:
                self.down.append(Down(cur))
                chans.append(cur)
                res //= 2
        self.mid = nn.ModuleList([ResBlock(cur, cur, tdim, drop), Attn(cur), ResBlock(cur, cur, tdim, drop)])
        self.up = nn.ModuleList()
        for i in reversed(range(len(mult))):
            for j in range(nres + 1):
                blocks = [ResBlock(cur + chans.pop(), ch * mult[i], tdim, drop)]
                cur = ch * mult[i]
                if res in attn_res:
                    blocks.append(Attn(cur))
                if i > 0 and j == nres:
                    blocks.append(Up(cur))
                    res *= 2
                self.up.append(nn.ModuleList(blocks))
        self.out = nn.Sequential(nn.GroupNorm(32, cur), nn.SiLU(), nn.Conv2d(cur, 3, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t):
        te = self.temb(timestep_embedding(t, self.ch))
        h = self.conv_in(x)
        hs = [h]
        for layer in self.down:
            if isinstance(layer, Down):
                h = layer(h)
            else:
                for b in layer:
                    h = _run(b, h, te)
            hs.append(h)
        for b in self.mid:
            h = _run(b, h, te)
        for layer in self.up:
            h = torch.cat([h, hs.pop()], dim=1)
            for b in layer:
                h = _run(b, h, te)
        return self.out(h)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ----------------------------------------------------------------------------
# Diffusion process and samplers
# ----------------------------------------------------------------------------
class Diffusion:
    def __init__(self, T=1000, schedule="linear", dev="cpu"):
        self.T = T
        if schedule == "linear":
            s = 1000.0 / T                                        # keep the same total noise for other T
            betas = torch.linspace(1e-4 * s, 0.02 * s, T, dtype=torch.float64)
        else:                                                     # cosine schedule (Nichol & Dhariwal, 2021)
            tt = torch.arange(T + 1, dtype=torch.float64) / T
            f = torch.cos((tt + 0.008) / 1.008 * math.pi / 2) ** 2
            betas = (1 - f[1:] / f[:-1]).clamp(max=0.999)
        self.betas = betas.float().to(dev)
        self.ac = torch.cumprod(1.0 - betas, dim=0).float().to(dev)    # alpha_bar_t, index t = 0..T-1

    def q_sample(self, x0, t, noise):
        a = self.ac[t][:, None, None, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def loss(self, model, x0, amp=True):
        t = torch.randint(0, self.T, (x0.size(0),), device=x0.device)
        noise = torch.randn_like(x0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and x0.is_cuda):
            pred = model(self.q_sample(x0, t, noise), t)
        return F.mse_loss(pred.float(), noise)

    @torch.no_grad()
    def sample(self, model, n, steps=100, eta=0.0, gen=None, amp=True, img=128):
        """DDIM sampling on `steps` of the T timesteps (eta=0 deterministic, eta=1 DDPM-like noise)."""
        dev = self.ac.device
        ts = torch.linspace(self.T - 1, 0, min(steps, self.T)).round().long().unique(sorted=True).flip(0).tolist()
        x = torch.randn(n, 3, img, img, device=dev, generator=gen)
        for i, t in enumerate(ts):
            tp = ts[i + 1] if i + 1 < len(ts) else -1
            a_t = self.ac[t]
            a_p = self.ac[tp] if tp >= 0 else torch.ones((), device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and x.is_cuda):
                eps = model(x, torch.full((n,), t, device=dev, dtype=torch.long)).float()
            x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1, 1)
            eps = (x - a_t.sqrt() * x0) / (1 - a_t).sqrt()           # eps consistent with the clipped x0
            sigma = eta * ((1 - a_p) / (1 - a_t)).sqrt() * (1 - a_t / a_p).sqrt()
            x = a_p.sqrt() * x0 + (1 - a_p - sigma ** 2).clamp(min=0).sqrt() * eps
            if tp >= 0 and eta > 0:
                x = x + sigma * torch.randn(x.shape, device=dev, generator=gen)
        return x.clamp(-1, 1)


# ----------------------------------------------------------------------------
# Evaluation (FID / IS with pytorch-ignite, as in the course blog)
# ----------------------------------------------------------------------------
def to_299(x):
    return F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False, antialias=True)


_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def prep(x, norm="imagenet"):
    """x in [-1,1] -> Inception input (ImageNet-normalised as torchvision expects; 'minus1' = ignite blog's [-1,1])."""
    if norm == "imagenet":
        x = ((x + 1.0) / 2.0 - _MEAN.to(x.device)) / _STD.to(x.device)
    return to_299(x)


def new_fid_metrics(dev):
    """(blog FID, pool FID). Blog FID = ignite's default (1000-d softmax probabilities, tiny scale).
    Pool FID = standard FID on 2048-d pooled features using the same ignite class."""
    from ignite.metrics import FID
    from ignite.metrics.gan.utils import InceptionModel
    fid_blog = FID(device=dev)
    fid_pool = FID(num_features=2048, feature_extractor=InceptionModel(return_features=True, device=dev), device=dev)
    return fid_blog, fid_pool


def patch_ignite_fid():
    """Replace ignite's slow matrix square root by an equivalent symmetric-eigenvalue computation (same value)."""
    try:
        import ignite.metrics.gan.fid as m
    except Exception:
        return False
    if not hasattr(m, "fid_score"):
        return False

    def fid_score_fast(mu1, mu2, sigma1, sigma2, eps=1e-6):
        mu1, mu2 = [t.detach().cpu().double().numpy() if torch.is_tensor(t) else np.asarray(t, np.float64)
                    for t in (mu1, mu2)]
        s1, s2 = [t.detach().cpu().double().numpy() if torch.is_tensor(t) else np.asarray(t, np.float64)
                  for t in (sigma1, sigma2)]
        w, v = np.linalg.eigh((s1 + s1.T) / 2)
        r1 = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
        mm = r1 @ s2 @ r1
        ev = np.linalg.eigvalsh((mm + mm.T) / 2)
        tr_covmean = np.sqrt(np.clip(ev, 0, None)).sum()
        return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2.0 * tr_covmean)

    m.fid_score = fid_score_fast
    return True


@torch.no_grad()
def compute_metrics(model, diff, real_u8, n, dev, seed, steps, eta, norm="imagenet", with_real_is=False, bs=100,
                    amp=True):
    """FID (blog + pool) of n generated vs n real images and IS; generated images are produced and scored in batches."""
    from ignite.metrics import InceptionScore
    patched = patch_ignite_fid()
    fid_blog, fid_pool = new_fid_metrics(dev)
    isc = InceptionScore(device=dev)
    isc_real = InceptionScore(device=dev) if with_real_is else None
    g = torch.Generator().manual_seed(seed)
    ridx = torch.randperm(real_u8.shape[0], generator=g)[:n].to(dev)
    gen = torch.Generator(device=dev).manual_seed(seed + 1)
    img = real_u8.shape[1]
    for i in range(0, len(ridx), bs):
        idx = ridx[i:i + bs]
        real = real_u8[idx].permute(0, 3, 1, 2).float() / 127.5 - 1.0
        fake = diff.sample(model, len(idx), steps, eta, gen, amp, img)
        real, fake = prep(real, norm), prep(fake, norm)
        fid_blog.update((fake, real))
        fid_pool.update((fake, real))
        isc.update(fake)
        if isc_real is not None:
            isc_real.update(real)
    out = dict(fid=float(fid_pool.compute()), fid_blog=float(fid_blog.compute()), is_fake=float(isc.compute()),
               fid_patched=patched)
    if isc_real is not None:
        out["is_real"] = float(isc_real.compute())
    del fid_blog, fid_pool, isc, isc_real
    torch.cuda.empty_cache()
    return out


def compute_metrics_safe(*args, **kwargs):
    """compute_metrics, retried with smaller batches if the GPU is out of memory."""
    kwargs.pop("bs", None)
    for bs in (100, 50, 25):
        try:
            return compute_metrics(*args, bs=bs, **kwargs)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"  [eval] out of memory with batch {bs}, retrying smaller", flush=True)
            time.sleep(20)
    return None


def augment(x, mode):
    """Histopathology has no preferred orientation: random flips (and 90-degree rotations for 'd4')."""
    if mode == "none":
        return x
    B = x.size(0)
    f = torch.rand(B, device=x.device) < 0.5
    x = torch.where(f[:, None, None, None], x.flip(3), x)
    if mode == "d4":
        v = torch.rand(B, device=x.device) < 0.5
        x = torch.where(v[:, None, None, None], x.flip(2), x)
        r = torch.rand(B, device=x.device) < 0.5
        x = torch.where(r[:, None, None, None], x.transpose(2, 3), x)
    return x


def moving_avg(x, k):
    x = np.asarray(x, dtype=np.float64)
    if len(x) < k:
        return x
    c = np.cumsum(np.insert(x, 0, 0.0))
    return (c[k:] - c[:-k]) / k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="histo128.npy", help="uint8 array (N,S,S,3), S=64/128, from preprocess_histo.py")
    ap.add_argument("--dummy", type=int, default=0, help="use this many random images instead of --data (smoke test)")
    ap.add_argument("--dummy_size", type=int, default=128, choices=[64, 128])
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=500, help="linear LR warm-up steps")
    ap.add_argument("--decay", choices=["none", "linear", "cosine"], default="cosine", help="LR decay over training")
    ap.add_argument("--T", type=int, default=1000, help="diffusion timesteps")
    ap.add_argument("--schedule", choices=["linear", "cosine"], default="linear", help="noise schedule")
    ap.add_argument("--ch", type=int, default=64, help="U-Net base width (multiple of 32)")
    ap.add_argument("--mult", default="1,2,2,4", help="channel multipliers per resolution level")
    ap.add_argument("--nres", type=int, default=2, help="residual blocks per level")
    ap.add_argument("--attn_res", default="16", help="comma list of resolutions with self-attention")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.999, help="EMA decay (with warm-up); EMA weights are evaluated")
    ap.add_argument("--clip", type=float, default=1.0, help="gradient clipping norm")
    ap.add_argument("--aug", choices=["none", "flip", "d4"], default="d4", help="data augmentation")
    ap.add_argument("--no_amp", action="store_true", help="disable bfloat16 autocast")
    ap.add_argument("--sample_steps", type=int, default=100, help="DDIM steps for the final evaluation")
    ap.add_argument("--eta", type=float, default=0.0, help="DDIM eta (0 deterministic, 1 DDPM-like)")
    ap.add_argument("--n_eval", type=int, default=5000, help="images for the final FID / IS")
    ap.add_argument("--eval_every", type=int, default=0, help="quick FID every k epochs (0 = off)")
    ap.add_argument("--quick_n", type=int, default=1000)
    ap.add_argument("--quick_steps", type=int, default=50)
    ap.add_argument("--norm", choices=["imagenet", "minus1"], default="imagenet")
    ap.add_argument("--n_show", type=int, default=64, help="images in samples.png / real.png (perfect square)")
    ap.add_argument("--ckpt_every", type=int, default=0, help="save out_dir/ckpt.pt every k epochs (0 = never)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--keep_every", type=int, default=0, help="also keep a full snapshot out_dir/snap_ep<N>.pt every k epochs (0 = never)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    os.makedirs(a.out_dir, exist_ok=True)
    amp = not a.no_amp

    # ---- data (whole dataset on the device as uint8)
    if a.dummy:
        arr = np.random.RandomState(a.seed).randint(0, 256, (a.dummy, a.dummy_size, a.dummy_size, 3), dtype=np.uint8)
    else:
        arr = np.load(a.data)
    assert arr.ndim == 4 and arr.shape[1] == arr.shape[2] and arr.shape[1] in (64, 128) and arr.shape[3] == 3 \
        and arr.dtype == np.uint8, arr.shape
    size = arr.shape[1]
    data = torch.from_numpy(arr).to(dev)
    N = data.shape[0]
    steps = N // a.batch_size
    total_steps = a.epochs * steps
    print(f"device {dev}; {N} images of {size}x{size}; {steps} steps/epoch", flush=True)

    # ---- model
    mult = tuple(int(m) for m in a.mult.split(","))
    attn_res = tuple(int(r) for r in a.attn_res.split(",") if r)
    model = UNet(a.ch, mult, a.nres, attn_res, a.dropout, size).to(dev)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    diff = Diffusion(a.T, a.schedule, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    print(f"U-Net params {n_params(model) / 1e6:.2f}M", flush=True)

    hist = dict(loss_it=[], epoch_loss=[], fid_epochs=[], fid_quick=[])
    gs, start_ep, elapsed = 0, 1, 0.0
    ck_path = os.path.join(a.out_dir, "ckpt.pt")
    if a.resume and os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        hist, gs, start_ep, elapsed = ck["hist"], ck["gs"], ck["epoch"] + 1, ck["elapsed"]
        print(f"resumed from {ck_path}: continuing at epoch {start_ep}/{a.epochs}", flush=True)
    fin_path = os.path.join(a.out_dir, "final.pt")
    if a.resume and os.path.exists(fin_path):          # training finished earlier, only the evaluation was interrupted
        fin = torch.load(fin_path, map_location=dev, weights_only=False)
        ema.load_state_dict(fin["ema"]); model.load_state_dict(fin["model"])
        hist, elapsed, start_ep = fin["hist"], fin["elapsed"], a.epochs + 1
        print(f"found {fin_path}: training already finished, going straight to the evaluation", flush=True)
    t0 = time.time() - elapsed * 60.0
    for ep in range(start_ep, a.epochs + 1):
        model.train()
        perm = torch.randperm(N, device=dev)
        tot = torch.zeros((), device=dev)
        for i in range(steps):
            frac = gs / total_steps
            mult_lr = min(1.0, (gs + 1) / max(1, a.warmup))
            if a.decay == "cosine":
                mult_lr *= 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * frac))
            elif a.decay == "linear":
                mult_lr *= 1.0 - 0.99 * frac
            for g_ in opt.param_groups:
                g_["lr"] = a.lr * mult_lr
            gs += 1
            x = data[perm[i * a.batch_size:(i + 1) * a.batch_size]].permute(0, 3, 1, 2).float() / 127.5 - 1.0
            x = augment(x, a.aug)
            loss = diff.loss(model, x, amp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
            with torch.no_grad():
                d = min(a.ema, (1.0 + gs) / (10.0 + gs))
                for pe, p in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d).add_(p.detach(), alpha=1.0 - d)
            tot += loss.detach()
            if i % 10 == 0:
                hist["loss_it"].append(float(loss))
        m = float(tot) / steps
        hist["epoch_loss"].append(m)
        msg = f"epoch {ep:3d}/{a.epochs}  loss {m:.4f}  lr {a.lr * mult_lr:.2e}  [{(time.time() - t0) / 60:.1f} min]"
        if a.eval_every and (ep % a.eval_every == 0 or ep == a.epochs):
            q = compute_metrics_safe(ema, diff, data, min(a.quick_n, N), dev, a.seed + 100, a.quick_steps, a.eta,
                                     norm=a.norm, amp=amp)
            if q is not None:                    # a skipped quick evaluation must never kill a long training run
                hist["fid_epochs"].append(ep); hist["fid_quick"].append(q["fid"])
                msg += f"  quick({min(a.quick_n, N)},{a.quick_steps} steps) FIDpool {q['fid']:.1f}  FIDblog {q['fid_blog']:.4f}  IS {q['is_fake']:.2f}"
            else:
                msg += "  quick eval skipped (out of memory)"
        print(msg, flush=True)
        if a.keep_every and ep % a.keep_every == 0 and ep < a.epochs:
            torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), hist=hist, gs=gs,
                            epoch=ep, elapsed=(time.time() - t0) / 60.0), os.path.join(a.out_dir, f"snap_ep{ep}.pt"))
        if a.ckpt_every and ep % a.ckpt_every == 0 and ep < a.epochs:
            torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), hist=hist, gs=gs,
                            epoch=ep, elapsed=(time.time() - t0) / 60.0), ck_path + ".tmp")
            os.replace(ck_path + ".tmp", ck_path)           # atomic: never leaves a half-written checkpoint
    train_min = (time.time() - t0) / 60
    if not os.path.exists(fin_path):
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), hist=hist, elapsed=train_min), fin_path + ".tmp")
        os.replace(fin_path + ".tmp", fin_path)        # trained weights are safe before the long evaluation starts
    if os.path.exists(ck_path):
        os.remove(ck_path)

    # ---- final evaluation of the EMA model
    res = None
    while res is None:                           # the final evaluation must not be skipped
        res = compute_metrics_safe(ema, diff, data, min(a.n_eval, N), dev, a.seed + 7, a.sample_steps, a.eta,
                                   norm=a.norm, with_real_is=True, amp=amp)
    print(f"FINAL  FID(pool,2048) {res['fid']:.2f}  FID(blog,softmax) {res['fid_blog']:.5f}  IS(fake) {res['is_fake']:.3f}  "
          f"IS(real) {res['is_real']:.3f}  (n={min(a.n_eval, N)}, {a.sample_steps} DDIM steps, eta {a.eta}, "
          f"fid_patched={res['fid_patched']})", flush=True)

    # ---- outputs
    torch.save(dict(ema=ema.state_dict(), args=vars(a)), os.path.join(a.out_dir, "ddpm.pt"))
    nrow = int(round(math.sqrt(a.n_show)))
    gen = torch.Generator(device=dev).manual_seed(a.seed + 3)
    s = diff.sample(ema, nrow * nrow, a.sample_steps, a.eta, gen, amp, size)
    save_image(s * 0.5 + 0.5, os.path.join(a.out_dir, "samples.png"), nrow=nrow, padding=2)
    ridx = torch.randperm(N, generator=torch.Generator().manual_seed(a.seed + 5))[:nrow * nrow].to(dev)
    save_image(data[ridx].permute(0, 3, 1, 2).float() / 255.0, os.path.join(a.out_dir, "real.png"), nrow=nrow, padding=2)

    with plt.rc_context({"font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 6.5, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "legend.fontsize": 6, "axes.linewidth": 0.6}):
        ncols = 2 if hist["fid_quick"] else 1
        fig, ax = plt.subplots(1, ncols, figsize=(2.8 * ncols, 1.4), squeeze=False)
        ax = ax[0]
        k = 20
        y = moving_avg(hist["loss_it"], k)
        ax[0].plot(np.arange(len(y)) * 10 + k * 5, y, lw=0.8)
        ax[0].set_yscale("log"); ax[0].set_xlabel("iteration"); ax[0].set_ylabel("MSE loss")
        ax[0].set_title("Training loss (moving avg.)")
        if ncols == 2:
            ax[1].plot(hist["fid_epochs"], hist["fid_quick"], marker="o", ms=2, lw=0.8)
            ax[1].set_xlabel("epoch"); ax[1].set_ylabel(f"FID ({min(a.quick_n, N)} imgs)")
            ax[1].set_title("FID during training")
        for a_ in ax:
            a_.tick_params(length=2, width=0.5)
        fig.tight_layout(pad=0.4, w_pad=0.8)
        fig.savefig(os.path.join(a.out_dir, "loss_curve.pdf"))
        plt.close(fig)

    out = dict(vars(a), img_size=int(size), n_images=int(N), steps_per_epoch=int(steps), params=n_params(model),
               train_minutes=train_min, n_eval_used=int(min(a.n_eval, N)),
               fid=res["fid"], fid_blog=res["fid_blog"], is_fake=res["is_fake"], is_real=res["is_real"],
               fid_patched=res["fid_patched"], final_loss=hist["epoch_loss"][-1], history=hist)
    with open(os.path.join(a.out_dir, "results.json"), "w") as f:
        json.dump(out, f)
    macros = dict(hpImg=size, hpEpochs=a.epochs, hpBatch=a.batch_size, hpLR=f"{a.lr:g}", hpT=a.T, hpSched=a.schedule,
                  hpCh=a.ch, hpEMA=a.ema, hpSteps=a.sample_steps, hpEta=f"{a.eta:g}", hpAug=a.aug,
                  hpParams=f"{n_params(model) / 1e6:.1f}M", hpNeval=out["n_eval_used"], resFID=f"{res['fid']:.2f}",
                  resFIDblog=f"{res['fid_blog']:.4f}", resIS=f"{res['is_fake']:.2f}", resISreal=f"{res['is_real']:.2f}",
                  resLoss=f"{out['final_loss']:.4f}")
    with open(os.path.join(a.out_dir, "results.tex"), "w") as f:
        for k_, v in macros.items():
            f.write(f"\\renewcommand{{\\{k_}}}{{{v}}}\n")
    if os.path.exists(fin_path):
        os.remove(fin_path)
    print(f"done in {train_min:.1f} min; wrote outputs to {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
