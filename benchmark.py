"""Measure training speed on your Mac and estimate total training time (no data needed)."""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from hw.model import count_params  # noqa: E402
from hw.train import Loss, make_model, rollout_loss, step_weights  # noqa: E402
from hw.utils import load_config, pick_device  # noqa: E402


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def main():
    cfg = load_config()
    tc = cfg["training"]
    dev = pick_device()
    H, W = 64, 80
    land = np.random.rand(H, W) > 0.5
    train_days = (cfg["period"]["train_seasons"][1] - cfg["period"]["train_seasons"][0] + 1) * 182
    batches = train_days // tc["batch_size"]
    print(f"device: {dev}   batches per epoch: ~{batches}")
    total = 0.0
    for mtype in ("coupled", "atm"):
        m = make_model(cfg, mtype, land).to(dev)
        lf = Loss(m.out_names, land, 0.7, 0.3, dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        res = {}
        for steps in (1, tc["rollout_steps"]):
            w = step_weights(steps, 0.1).to(dev)
            x = torch.randn(tc["batch_size"], len(m.in_names), H, W, device=dev)
            y = torch.randn(tc["batch_size"], steps, len(m.out_names), H, W, device=dev)
            for i in range(13):
                if i == 3:
                    sync(dev)
                    t0 = time.time()
                loss = rollout_loss(m, x, y, steps, w, lf, steps, ckpt=tc.get("gradient_checkpointing", True))
                opt.zero_grad()
                loss.backward()
                opt.step()
            sync(dev)
            res[steps] = (time.time() - t0) / 10
        ep1, ep7 = res[1] * batches, res[tc["rollout_steps"]] * batches
        t_multi = tc["pretrain_epochs"] * ep1 + tc["multistep_epochs"] * ep7
        t_single = tc["singlestep_epochs"] * ep1
        total += t_multi + t_single
        print(f"{mtype:8s} {count_params(m)/1e6:.2f} M params | 1-step batch {res[1]*1000:.0f} ms, "
              f"7-step batch {res[7]*1000:.0f} ms | multi-step model ≈ {t_multi/3600:.1f} h, "
              f"single-step model ≈ {t_single/3600:.1f} h")
    print(f"\nall four models ≈ {total/3600:.1f} h of training (plus a few % for validation)")


if __name__ == "__main__":
    main()
