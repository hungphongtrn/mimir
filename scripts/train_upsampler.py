"""Train the lightweight Grid4To16Upsampler on rae_grid16_train.pt for crisp RAE decoding."""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from mimir.model_v2 import Grid4To16Upsampler


def main():
    fdir = Path("data/features_v2")
    ckpt_out = Path("checkpoints/v2_upsampler_4to16.pt")
    device = torch.device("cuda")

    g16_train = torch.load(fdir / "rae_grid16_train.pt", weights_only=False)
    g16_val = torch.load(fdir / "rae_grid16_val.pt", weights_only=False)

    z16_tr = torch.cat([v.float() for v in g16_train.values()], dim=0)  # [N_tr, 768, 16, 16]
    z16_va = torch.cat([v.float() for v in list(g16_val.values())[:20]], dim=0)
    print(f"Upsampler data: train={z16_tr.shape[0]} frames, val={z16_va.shape[0]} frames")

    z4_tr = F.adaptive_avg_pool2d(z16_tr, (4, 4))
    z4_va = F.adaptive_avg_pool2d(z16_va, (4, 4))

    # Measure bilinear baseline on val
    bilin = F.interpolate(z4_va, size=(16, 16), mode="bilinear", align_corners=False)
    bilin_cos = F.cosine_similarity(bilin.flatten(1), z16_va.flatten(1), dim=-1).mean().item()
    bilin_mse = F.mse_loss(bilin, z16_va).item()
    print(f"Bilinear baseline: val_mse={bilin_mse:.4f} val_cos={bilin_cos:.4f}")

    model = Grid4To16Upsampler(channels=768, hidden=512).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    epochs = 25
    bs = 32
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(z16_tr.shape[0])
        loss_sum = 0.0
        steps = 0
        for i in range(0, z16_tr.shape[0], bs):
            idx = perm[i : i + bs]
            xb = z4_tr[idx].to(device)
            yb = z16_tr[idx].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(xb)
                loss = 0.5 * F.mse_loss(pred, yb) + 0.5 * (
                    1.0 - F.cosine_similarity(pred.flatten(1), yb.flatten(1), dim=-1).mean()
                )
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach().item())
            steps += 1

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            model.eval()
            with torch.inference_mode():
                val_mses, val_coss = [], []
                for i in range(0, z16_va.shape[0], bs):
                    xb = z4_va[i : i + bs].to(device)
                    yb = z16_va[i : i + bs].to(device)
                    pb = model(xb)
                    val_mses.append(F.mse_loss(pb, yb).item())
                    val_coss.append(F.cosine_similarity(pb.flatten(1), yb.flatten(1), dim=-1).mean().item())
                print(
                    f"  ep {ep:2d}/{epochs} | train_loss={loss_sum/steps:.4f} | "
                    f"val_mse={sum(val_mses)/len(val_mses):.4f} val_cos={sum(val_coss)/len(val_coss):.4f} | t={time.time()-t0:.1f}s"
                )

    torch.save(model.state_dict(), ckpt_out)
    print(f"Saved upsampler -> {ckpt_out}")


if __name__ == "__main__":
    main()
