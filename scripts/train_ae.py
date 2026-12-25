import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aecodec.data import SegmentDataset, from_int16  # noqa: E402
from aecodec.losses import CodecLoss  # noqa: E402
from aecodec.model import SpeechAE  # noqa: E402

VAL_CONDITIONS = [("clean", None, False), ("awgn10", 10.0, False), ("awgn4", 4.0, False), ("ray10", 10.0, True)]


@torch.no_grad()
def validate(model, crit, val, device, batch=32):
    model.eval()
    res = {}
    #test clean audio and each noisy channel separately
    for name, snr, ray in VAL_CONDITIONS:
        #repeat the same noise on every validation run
        g = torch.Generator(device=device).manual_seed(123)
        losses, num, den = [], 0.0, 0.0
        #run validation in batches to keep memory usage down
        for i in range(0, len(val), batch):
            x = val[i : i + batch].to(device)
            s = None if snr is None else torch.full((len(x),), snr, device=device)
            r = torch.full((len(x),), ray, dtype=torch.bool, device=device)
            y = model(x, s, r, generator=g)
            #weight the last batch by its actual size
            losses.append(crit(y, x)[0].item() * len(x))
            num += (x ** 2).sum().item()
            den += ((x - y) ** 2).sum().item()
        #get snr from the total signal and error energies
        res[f"loss_{name}"] = sum(losses) / len(val)
        res[f"snr_{name}"] = 10 * math.log10(num / max(den, 1e-12))
    #average the losses across all four conditions
    res["loss_val"] = float(np.mean([res[f"loss_{n}"] for n, _, _ in VAL_CONDITIONS]))
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kbps", type=float, default=8.0)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--arch", default="frame", choices=["frame", "deep"])
    ap.add_argument("--qbits", type=int, default=4, help="quantizer bits per latent value")
    ap.add_argument("--channels", default=None, help="frame: '512'; deep: '16,32,64,128,256'")
    ap.add_argument("--crop", type=int, default=8000, help="training crop length (multiple of 320)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--max-minutes", type=float, default=1e9)
    ap.add_argument("--soft-frac", type=float, default=0.1, help="fraction of steps with a continuous latent")
    ap.add_argument("--clean-frac", type=float, default=0.25,
                    help="fraction of steps with an error-free channel (1.0 = ablation: no channel training)")
    ap.add_argument("--snr-min", type=float, default=0.0)
    ap.add_argument("--snr-max", type=float, default=20.0)
    ap.add_argument("--p-rayleigh", type=float, default=0.5)
    ap.add_argument("--mse-weight", type=float, default=1000.0)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-size", type=int, default=256)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    #crops need to contain whole frames
    assert a.crop % 320 == 0

    #fix the seeds so we can repeat a run
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    #use the gpu if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tag = f"{a.kbps:g}k"
    #give each checkpoint its own training log
    out = Path(a.out or f"checkpoints/ae_{tag}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    log_path = Path(f"results/train_log_{out.stem}.csv")

    #shuffle the training clips and take random crops
    ds = SegmentDataset(Path(a.data) / "train.npy", crop=a.crop, train=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, drop_last=True,
                                     num_workers=a.workers, persistent_workers=a.workers > 0)
    #use the same validation subset at every checkpoint
    vraw = np.load(Path(a.data) / "val.npy", mmap_mode="r")
    vidx = np.random.RandomState(0).choice(len(vraw), min(a.val_size, len(vraw)), replace=False)
    val = torch.from_numpy(from_int16(np.asarray(vraw[np.sort(vidx)]))).unsqueeze(1)

    #frame takes one channel width, deep takes one per stage
    channels = a.channels or ("512" if a.arch == "frame" else "16,32,64,128,256")
    model = SpeechAE(a.kbps, tuple(int(c) for c in channels.split(",")), a.arch, a.qbits).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} bitrate={a.kbps} kbps ({model.dims} dims x {a.qbits} bits = {model.bits} bits/frame) params={n_params / 1e6:.2f}M "
          f"train segments={len(ds)}", flush=True)
    #combine waveform and spectral loss for training
    crit = CodecLoss(a.mse_weight).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.8, 0.99), weight_decay=1e-5)
    #warm up over 500 steps then decay towards 5% of the starting rate
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(s, a.max_steps) / a.max_steps))))

    #log the loss and snr for each validation condition
    fields = ["step", "minutes", "lr", "train_loss", "train_mse", "train_stft", "loss_val"] + \
             [f"{k}_{n}" for n, _, _ in VAL_CONDITIONS for k in ("loss", "snr")]
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    step, best, t0 = 0, float("inf"), time.time()
    run = {"loss": [], "mse": [], "stft": []}
    model.train()
    done = False
    #keep looping over the data until we hit either limit
    while not done:
        for x in dl:
            x = x.to(device)
            B = x.shape[0]
            #quantize first, add noise later
            if step < a.clean_frac * a.max_steps:
                snr, ray = None, None
            else:
                #pick a random snr and channel for each clip
                snr = torch.empty(B, device=device).uniform_(a.snr_min, a.snr_max)
                ray = torch.rand(B, device=device) < a.p_rayleigh
            #start rounding after soft_frac of the training steps
            y = model(x, snr, ray, hard=step >= a.soft_frac * a.max_steps)
            loss, parts = crit(y, x)
            #clear the old gradients before backprop
            opt.zero_grad(set_to_none=True)
            loss.backward()
            #clip large gradients before updating the weights
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run["loss"].append(loss.item()); run["mse"].append(parts["mse"]); run["stft"].append(parts["stft"])

            #stop on time or step count, whichever comes first
            minutes = (time.time() - t0) / 60
            done = step >= a.max_steps or minutes >= a.max_minutes
            #always validate on the last step too
            if step % a.val_every == 0 or done:
                v = validate(model, crit, val, device)
                #average the training losses since the last check
                row = dict(step=step, minutes=round(minutes, 2), lr=sched.get_last_lr()[0],
                           train_loss=np.mean(run["loss"]), train_mse=np.mean(run["mse"]),
                           train_stft=np.mean(run["stft"]), **v)
                run = {k: [] for k in run}
                with open(log_path, "a", newline="") as f:
                    csv.writer(f).writerow([row[k] for k in fields])
                #wait for noisy training before picking the best model
                noisy_phase = step >= a.clean_frac * a.max_steps
                #the clean-only run uses just the clean loss
                score = v["loss_clean"] if a.clean_frac >= 1 else v["loss_val"]
                if score < best and (noisy_phase or a.clean_frac >= 1):
                    best = score
                    torch.save({"model": model.state_dict(), "config": model.config, "step": step, "val": v}, out)
                print(f"step {step:6d} {minutes:6.1f} min | train {row['train_loss']:.3f} | val {v['loss_val']:.3f} "
                      f"| SNR clean {v['snr_clean']:.2f} awgn10 {v['snr_awgn10']:.2f} awgn4 {v['snr_awgn4']:.2f} "
                      f"ray10 {v['snr_ray10']:.2f} dB{' *' if score == best else ''}", flush=True)
            if done:
                break
    if not out.exists():  #in case training stopped during the clean phase
        torch.save({"model": model.state_dict(), "config": model.config, "step": step, "val": v}, out)
    print(f"finished: {step} steps in {(time.time() - t0) / 60:.1f} min, best val loss {best:.3f} -> {out}")


if __name__ == "__main__":
    main()
