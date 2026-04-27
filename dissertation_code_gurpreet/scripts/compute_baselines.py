import os, json, numpy as np, sys, time
from tqdm import tqdm
from datetime import datetime, timedelta
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import FEATURES, ALL_LEADTIMES, ALL_PM_KEYS, RESULTS_DIR, CROP_SLICE, DATA_DIR
from models.dataset import discover_timestamps, split_data

def main():
    import argparse
    pa = argparse.ArgumentParser()
    pa.add_argument("--key", default="pm2p5", choices=ALL_PM_KEYS)
    pa.add_argument("--data-dir", default=DATA_DIR)
    pa.add_argument("--results-dir", default=RESULTS_DIR)
    args = pa.parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    key = args.key
    print(f"\nBaselines for {key}", flush=True)
    results = {}
    for lt in ALL_LEADTIMES:
        ts = discover_timestamps(args.data_dir, 1, lt)
        _, _, test_ts = split_data(ts, "chrono")
        ssq, sab, sbi, n = 0.0, 0.0, 0.0, 0
        t0 = time.time()
        for ts_str in tqdm(test_ts, desc=f"  t={lt}h", leave=False):
            t = datetime.strptime(ts_str, "%Y-%m-%d_%H")
            tt = t + timedelta(hours=lt)
            cp = os.path.join(args.data_dir, f"{ts_str}_0.npz")
            tp = os.path.join(args.data_dir, f"{tt.strftime('%Y-%m-%d_%H')}_0.npz")
            if not (os.path.exists(cp) and os.path.exists(tp)): continue
            c = np.load(cp)[key][CROP_SLICE,CROP_SLICE] * 1e9
            t_arr = np.load(tp)[key][CROP_SLICE,CROP_SLICE] * 1e9
            d = c - t_arr
            ssq += np.sum(d**2); sab += np.sum(np.abs(d)); sbi += np.sum(d); n += 1
        if n == 0: continue
        px = 128*128*n
        results[str(lt)] = dict(persistence_rmse=float(np.sqrt(ssq/px)), persistence_mae=float(sab/px), persistence_bias=float(sbi/px), n=n)
        print(f"  t={lt}h: RMSE={results[str(lt)]['persistence_rmse']:.2f} (n={n}, {time.time()-t0:.0f}s)", flush=True)
    out = os.path.join(args.results_dir, f"baselines_{key}.json")
    with open(out, "w") as f: json.dump(results, f, indent=2)
    print(f"Saved: {out}", flush=True)

if __name__ == "__main__": main()
