import os, sys, json, random, time, numpy as np, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, RandomSampler
from configs.config import (get_parser, resolve_config, run_name,
                            FEATURES, ACCUMULATION_STEPS, GRAD_CLIP, PATIENCE, WARMUP_EPOCHS)
from models.unet import UNet2D, count_parameters
from models.dataset import CAMSDataset, discover_timestamps, split_data
from models.loss_config import build_loss

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def warmup_cosine(opt, we, te, spe):
    ws, ts = we*spe, te*spe
    return torch.optim.lr_scheduler.LambdaLR(opt,
        lambda s: s/max(ws,1) if s < ws else 0.5*(1+np.cos(np.pi*(s-ws)/max(ts-ws,1))))

def main():
    args = resolve_config(get_parser("Train U-Net").parse_args())
    set_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rn = run_name(args)
    print(f"\n{'='*60}", flush=True)
    print(f"  U-Net Training: {rn}", flush=True)
    print(f"  Key={args.key}  LT={args.leadtime}h  T={args.input_timesteps}  Enc={args.features_enc}", flush=True)
    print(f"  Residual={args.residual}  Tanh={args.use_tanh}  Device={dev}", flush=True)
    print(f"{'='*60}\n", flush=True)

    ts = discover_timestamps(args.data_dir, args.input_timesteps, args.leadtime)
    tr, va, _ = split_data(ts, args.split)
    print(f"Split: train={len(tr)} val={len(va)}", flush=True)


    kw = dict(key=args.key, data_dir=args.data_dir)
    use_film = getattr(args, "use_film", False)
    tr_ds = CAMSDataset(tr, leadtime=args.leadtime, input_timesteps=args.input_timesteps,
                        residual=args.residual, return_tau=use_film, **kw)
    va_ds = CAMSDataset(va, leadtime=args.leadtime, input_timesteps=args.input_timesteps,
                        residual=args.residual, return_tau=use_film, **kw)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, sampler=RandomSampler(tr_ds),
                           num_workers=args.num_workers, pin_memory=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size,
                           num_workers=args.num_workers, pin_memory=True)

    model = UNet2D(in_ch=args.in_channels, out_ch=args.out_channels,
                   features=args.features_enc, use_tanh=args.use_tanh,
                   use_film=getattr(args, "use_film", False)).to(dev)
    print(f"Params: {count_parameters(model)}", flush=True)

    criterion = build_loss(args)
    print(f"Loss: {criterion.summary_str()}", flush=True)

    loss_params = list(criterion.parameters()) if hasattr(criterion, "log_vars") else []
    optimizer = optim.AdamW(list(model.parameters()) + loss_params, lr=args.lr, weight_decay=5e-4)
    scheduler = warmup_cosine(optimizer, WARMUP_EPOCHS, args.epochs, len(tr_loader))

    ckpt_path = os.path.join(args.ckpt_dir, f"{rn}.pt")
    log_path = os.path.join(args.results_dir, f"{rn}_train_log.json")
    best_val, pat_ctr, history = float("inf"), 0, []
    key_idx = FEATURES[0].index(args.key)
    n_ch = len(FEATURES[0])
    t_start = time.time()

    for epoch in range(args.epochs):
        model.train()
        t_loss = 0.0
        optimizer.zero_grad()

        for bi, batch in enumerate(tr_loader):
            if use_film:
                inputs, targets, tau = batch
                inputs, targets, tau = inputs.float().to(dev), targets.float().to(dev), tau.to(dev)
            else:
                inputs, targets = batch
                inputs, targets = inputs.float().to(dev), targets.float().to(dev)
                tau = None
            outputs = model(inputs, tau=tau) if use_film else model(inputs)
            last_start = (args.input_timesteps - 1) * n_ch
            input_pm = inputs[:, last_start + key_idx, 64:192, 64:192].unsqueeze(1)
            if args.residual:
                loss = criterion(outputs, targets, input_pm) / ACCUMULATION_STEPS
            else:
                loss = criterion(outputs, targets) / ACCUMULATION_STEPS
            loss.backward()
            if (bi + 1) % ACCUMULATION_STEPS == 0:
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
                optimizer.zero_grad()
            scheduler.step()
            t_loss += loss.item() * ACCUMULATION_STEPS
        t_loss /= len(tr_loader)

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for batch in va_loader:
                if use_film:
                    inputs, targets, tau = batch
                    inputs, targets, tau = inputs.float().to(dev), targets.float().to(dev), tau.to(dev)
                else:
                    inputs, targets = batch
                    inputs, targets = inputs.float().to(dev), targets.float().to(dev)
                    tau = None
                outputs = model(inputs, tau=tau) if use_film else model(inputs)
                last_start = (args.input_timesteps - 1) * n_ch
                input_pm = inputs[:, last_start + key_idx, 64:192, 64:192].unsqueeze(1)
                if args.residual:
                    v_loss += criterion(outputs, targets, input_pm).item()
                else:
                    v_loss += criterion(outputs, targets).item()
        v_loss /= len(va_loader)

        lr_now = optimizer.param_groups[0]["lr"]
        history.append(dict(epoch=epoch+1, train_loss=t_loss, val_loss=v_loss, lr=lr_now))

        saved = ""
        if v_loss < best_val:
            best_val = v_loss
            pat_ctr = 0
            torch.save(dict(epoch=epoch, model_state_dict=model.state_dict(),
                            val_loss=v_loss, config=vars(args)), ckpt_path)
            saved = "  * saved"
        else:
            pat_ctr += 1

        # Nohup-friendly: full line every 5 epochs, or on save
        if (epoch + 1) % 5 == 0 or epoch == 0 or saved:
            elapsed = time.time() - t_start
            eta = elapsed / (epoch + 1) * (args.epochs - epoch - 1)
            print(f"Epoch {epoch+1}/{args.epochs}  train={t_loss:.6f}  val={v_loss:.6f}  "
                  f"lr={lr_now:.2e}  [{elapsed/60:.0f}m / ~{eta/60:.0f}m left]{saved}", flush=True)

        if pat_ctr >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1}", flush=True)
            break

    with open(log_path, "w") as f:
        json.dump(dict(run_name=rn, config=vars(args), history=history), f, indent=2, default=str)
    total = time.time() - t_start
    print(f"\nDone in {total/60:.0f}m. Best val={best_val:.6f}  Ckpt: {ckpt_path}", flush=True)

if __name__ == "__main__":
    main()
