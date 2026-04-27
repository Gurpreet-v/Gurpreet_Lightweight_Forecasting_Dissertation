import os, json, numpy as np, pandas as pd, torch, time
from datetime import datetime
from configs.config import (get_parser, resolve_config, run_name,
                            FEATURES, CROP_SLICE, SEASONS)
from models.unet import UNet2D
from models.dataset import CAMSDataset, discover_timestamps, split_data, denormalize
from metrics import compute_all_metrics

def main():
    args = resolve_config(get_parser("Test U-Net").parse_args())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    key, rn = args.key, run_name(args)
    key_idx = FEATURES[0].index(key)
    n_ch = len(FEATURES[0])

    print(f"\n{'='*60}\n  U-Net Test: {rn}\n{'='*60}\n", flush=True)

    ts = discover_timestamps(args.data_dir, args.input_timesteps, args.leadtime)
    _, _, test_ts = split_data(ts, args.split)
    print(f"Test samples: {len(test_ts)}", flush=True)

    use_film = getattr(args, "use_film", False)
    test_ds = CAMSDataset(test_ts, key=key, leadtime=args.leadtime,
                          input_timesteps=args.input_timesteps,
                          residual=args.residual, data_dir=args.data_dir,
                          return_tau=use_film)

    ckpt_path = os.path.join(args.ckpt_dir, f"{rn}.pt")
    if not os.path.exists(ckpt_path):
        print(f"ERROR: No checkpoint at {ckpt_path}")
        return
    model = UNet2D(in_ch=args.in_channels, out_ch=args.out_channels,
                   features=args.features_enc, use_tanh=args.use_tanh,
                   use_film=use_film).to(dev)
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.eval()
    print(f"Loaded: {ckpt_path} (epoch {ckpt.get('epoch', '?')})", flush=True)

    results = []
    t0 = time.time()
    for idx in range(len(test_ts)):
        sample = test_ds[idx]
        if use_film:
            inp_np, tgt_np, tau_np = sample
            tau = torch.tensor([tau_np]).to(dev)
        else:
            inp_np, tgt_np = sample
            tau = None
        inp = torch.tensor(inp_np).unsqueeze(0).float().to(dev)
        with torch.no_grad():
            out = model(inp, tau=tau) if use_film else model(inp)
            pred_n = out[0, 0].cpu().numpy()
        tgt_n = tgt_np[0]
        last_start = (args.input_timesteps - 1) * n_ch
        cur_n = inp_np[last_start + key_idx, 64:192, 64:192]
        if args.residual:
            tgt_abs, pred_abs = tgt_n + cur_n, pred_n + cur_n
        else:
            tgt_abs, pred_abs = tgt_n, pred_n
        tgt_ug = denormalize(tgt_abs, key) * 1e9
        pred_ug = denormalize(pred_abs, key) * 1e9
        cur_ug = denormalize(cur_n, key) * 1e9
        m = compute_all_metrics(pred_ug, tgt_ug, current_pm=cur_ug)
        ts_dt = datetime.strptime(test_ts[idx], "%Y-%m-%d_%H")
        m["timestamp"] = test_ts[idx]
        m["month"] = ts_dt.month
        m["season"] = next((s for s, ms in SEASONS.items() if ts_dt.month in ms), "?")
        results.append(m)
        if (idx + 1) % 200 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (idx + 1) * (len(test_ts) - idx - 1)
            print(f"  {idx+1}/{len(test_ts)}  [{elapsed/60:.0f}m / ~{eta/60:.0f}m left]", flush=True)

    df = pd.DataFrame(results)
    csv_path = os.path.join(args.results_dir, f"{rn}_test.csv")
    df.to_csv(csv_path, index=False)
    num = df.select_dtypes(include=[np.number]).columns
    overall = df[num].mean().to_dict()
    by_season = {}
    for s in SEASONS:
        mask = df["season"] == s
        if mask.any():
            by_season[s] = df.loc[mask, num].mean().to_dict()
    by_month = {}
    for mo in sorted(df["month"].unique()):
        mask = df["month"] == mo
        if mask.any():
            by_month[str(int(mo))] = df.loc[mask, num].mean().to_dict()
    summary = dict(run_name=rn, overall=overall, by_season=by_season,
                   by_month=by_month, config=vars(args))
    json_path = os.path.join(args.results_dir, f"{rn}_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    txt_path = os.path.join(args.results_dir, f"{rn}_results.txt")
    sep = "=" * 60
    with open(txt_path, "w") as f:
        f.write(f"{rn}\n{sep}\n")
        for k in ["rmse","mae","bias","ssim","r2","skill_score","nrmse","fac2"]:
            if k in overall: f.write(f"  {k:25s}: {overall[k]:.4f}\n")
        f.write(f"\nSeasonal RMSE:\n")
        for s, d in by_season.items():
            if "rmse" in d: f.write(f"  {s:20s}: {d['rmse']:.4f}\n")
    print(f"\nResults: {csv_path}\nSummary: {json_path}\nReadable: {txt_path}", flush=True)
    print(f"\nRMSE={overall.get('rmse',0):.4f}  SSIM={overall.get('ssim',0):.4f}  "
          f"SS={overall.get('skill_score',0):.4f}", flush=True)

if __name__ == "__main__":
    main()