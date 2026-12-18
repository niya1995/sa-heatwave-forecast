"""Training: single-step loss, or single-step pre-training + multi-step loss (Eq. 1)."""
import csv
import math
import os
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

from .data import Store, WindowDataset
from .model import HeatwaveNet, count_params
from .utils import pick_device, seed_everything
from .variables import IDX, SOIL


def step_weights(n, decay):
    w = np.exp(-decay * np.arange(1, n + 1))
    return torch.tensor(w / w.sum(), dtype=torch.float32)


class Loss:
    """0.7 * MSE + 0.3 * Fourier amplitude loss; soil channels count over land only."""

    def __init__(self, out_names, land, mse_w, spec_w, device):
        self.mse_w, self.spec_w = mse_w, spec_w
        lm = torch.as_tensor(land, dtype=torch.float32, device=device)
        m = torch.ones(len(out_names), *lm.shape, device=device)
        for i, n in enumerate(out_names):
            if n in SOIL:
                m[i] = lm
        self.mask = m[None]                        # (1, C, H, W)
        self.norm = self.mask.sum((-1, -2))        # pixels per channel

    def __call__(self, pred, target):
        d2 = ((pred - target) ** 2) * self.mask
        mse = (d2.sum((-1, -2)) / self.norm).mean()
        fp = torch.fft.rfft2(pred * self.mask, norm="ortho").abs()
        ft = torch.fft.rfft2(target * self.mask, norm="ortho").abs()
        spec = ((fp - ft) ** 2).mean()
        return self.mse_w * mse + self.spec_w * spec


def rollout_loss(model, x, y, steps, weights, loss_fn, step_cap, ckpt=False):
    """x: (B,Cin,H,W); y: (B,K,Cout,H,W). Returns weighted multi-step loss.

    ckpt=True recomputes each step's activations during backward (gradient
    checkpointing): ~25% slower but memory no longer grows with the number of
    rollout steps, which is what makes 7-step training fit in 16 GB.
    """
    total = 0.0
    for t in range(steps):
        lead = torch.full((x.shape[0],), min(t + 1, step_cap), device=x.device)
        if ckpt and steps > 1 and torch.is_grad_enabled():
            out = checkpoint(model, x, lead, use_reentrant=False)
        else:
            out = model(x, lead)
        total = total + weights[t] * loss_fn(out, y[:, t])
        x = model.next_input(out)
    return total


def make_model(cfg, model_type, land):
    base = cfg["model"]["base_channels"] if model_type == "coupled" else cfg["model"]["atm_base_channels"]
    return HeatwaveNet(model_type, land, base=base, emb_dim=cfg["model"]["emb_dim"])


def run_name(model_type, loss_type):
    return f"{model_type}_{loss_type}"


def train(cfg, model_type, loss_type, resume=False, max_batches=None):
    tc = cfg["training"]
    seed_everything(tc["seed"])
    device = pick_device()
    store = Store(cfg["paths"]["processed_dir"])
    model = make_model(cfg, model_type, store.land).to(device)
    name = run_name(model_type, loss_type)
    ck_dir = cfg["paths"]["checkpoint_dir"]
    print(f"[{name}] device={device}  parameters={count_params(model)/1e6:.2f} M")

    in_idx = [IDX[n] for n in model.in_names]
    out_idx = [IDX[n] for n in model.out_names]
    K = tc["rollout_steps"]
    mk = lambda seas, k, shuffle: DataLoader(  # noqa: E731
        WindowDataset(store, seas, k, in_idx, out_idx), batch_size=tc["batch_size"],
        shuffle=shuffle, num_workers=tc["num_workers"], drop_last=shuffle,
        persistent_workers=tc["num_workers"] > 0)
    tr_single = mk(cfg["period"]["train_seasons"], 1, True)
    tr_multi = mk(cfg["period"]["train_seasons"], K, True) if loss_type == "multi" else None
    val = mk(cfg["period"]["val_seasons"], K, False)
    print(f"  train samples: {len(tr_single.dataset)}  val samples: {len(val.dataset)}")

    loss_fn = Loss(model.out_names, store.land, tc["mse_weight"], tc["spectral_weight"], device)
    w_multi = step_weights(K, tc["decay"]).to(device)
    w_one = torch.tensor([1.0], device=device)

    if loss_type == "multi":
        phases = [("single", tc["pretrain_epochs"]), ("multi", tc["multistep_epochs"])]
    else:
        phases = [("single", tc["singlestep_epochs"])]

    state = {"phase": 0, "epoch": 0, "best": math.inf}
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    last_path = os.path.join(ck_dir, f"{name}_last.pt")
    if resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        print(f"  resumed at phase {state['phase']} epoch {state['epoch']}")

    log_path = os.path.join(ck_dir, f"{name}_log.csv")
    new_log = not (resume and os.path.exists(log_path))
    logf = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["phase", "epoch", "train_loss", "val_rollout_loss", "lr", "seconds"])

    for p in range(state["phase"], len(phases)):
        kind, n_ep = phases[p]
        loader = tr_single if kind == "single" else tr_multi
        steps, weights = (1, w_one) if kind == "single" else (K, w_multi)
        step_cap = 1 if kind == "single" else K
        if state["epoch"] == 0:
            for g in opt.param_groups:
                g["lr"] = tc["lr"]
            state["best"] = math.inf
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, factor=0.5, patience=tc["plateau_patience"], min_lr=tc["min_lr"])
        is_final_phase = p == len(phases) - 1
        for ep in range(state["epoch"], n_ep):
            t0 = time.time()
            model.train()
            tot, nb = 0.0, 0
            for bi, (x, y) in enumerate(loader):
                if max_batches and bi >= max_batches:
                    break
                x, y = x.to(device), y.to(device)
                loss = rollout_loss(model, x, y, steps, weights, loss_fn, step_cap,
                                    ckpt=tc.get("gradient_checkpointing", True))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += loss.item()
                nb += 1
            vl = evaluate_rollout(model, val, K, w_multi, loss_fn, step_cap, device, max_batches)
            sched.step(vl)
            dt = time.time() - t0
            lr = opt.param_groups[0]["lr"]
            log.writerow([kind, ep + 1, tot / max(nb, 1), vl, lr, round(dt, 1)])
            logf.flush()
            remaining = (n_ep - ep - 1) * dt
            print(f"  {kind:6s} epoch {ep+1:3d}/{n_ep}  train {tot/max(nb,1):.4f}  "
                  f"val(7-day) {vl:.4f}  lr {lr:.1e}  {dt:.0f}s  (phase ETA {remaining/60:.0f} min)")
            state["epoch"] = ep + 1
            if is_final_phase and vl < state["best"]:
                state["best"] = vl
                save(model, cfg, model_type, loss_type, step_cap, os.path.join(ck_dir, f"{name}_best.pt"))
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state}, last_path)
        state["phase"], state["epoch"] = p + 1, 0
    logf.close()
    print(f"[{name}] finished. Best val rollout loss {state['best']:.4f}")


@torch.no_grad()
def evaluate_rollout(model, loader, K, weights, loss_fn, step_cap, device, max_batches=None):
    model.eval()
    tot, n = 0.0, 0
    for bi, (x, y) in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        tot += rollout_loss(model, x, y, K, weights, loss_fn, step_cap).item() * x.shape[0]
        n += x.shape[0]
    return tot / max(n, 1)


def save(model, cfg, model_type, loss_type, step_cap, path):
    torch.save({"model": model.state_dict(), "model_type": model_type, "loss_type": loss_type,
                "step_cap": step_cap, "cfg_model": cfg["model"]}, path)


def load(path, cfg, land, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = make_model(cfg, ck["model_type"], land).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck
