import os, numpy as np
from datetime import datetime, timedelta
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from configs.config import FEATURES, CHANNEL_RANGES, INPUT_SIZE, CROP_SLICE, CHRONO_VAL_START, TEST_YEAR, SEED

def normalize(data, ch):
    mn, mx = CHANNEL_RANGES[ch]
    ma = max(abs(mn), abs(mx))
    return data / ma if ma > 0 else data

def denormalize(data, ch):
    mn, mx = CHANNEL_RANGES[ch]
    return data * max(abs(mn), abs(mx))

class CAMSDataset(Dataset):
    def __init__(self, timestamps, key="pm2p5", leadtime=6, input_timesteps=1,
                 residual=True, data_dir="../../data", return_tau=False):
        self.data = sorted(timestamps)
        self.key, self.leadtime = key, leadtime
        self.input_timesteps, self.residual = input_timesteps, residual
        self.data_dir, self.return_tau = data_dir, return_tau
        self.key_idx = FEATURES[0].index(key)

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        ts = datetime.strptime(self.data[idx], "%Y-%m-%d_%H")
        inp = []
        for i in reversed(range(self.input_timesteps)):
            step = []
            for pl, fnames in FEATURES.items():
                t = ts - timedelta(hours=12*i)
                p = os.path.join(self.data_dir, f"{t.strftime('%Y-%m-%d_%H')}_{pl}.npz")
                if os.path.exists(p):
                    d = np.load(p)
                    for k in fnames: step.append(normalize(d[k], k))
                else:
                    for k in fnames: step.append(np.zeros((INPUT_SIZE,INPUT_SIZE), dtype=np.float32))
            inp.append(step)
        inp = np.array(inp, dtype=np.float32)

        tts = ts + timedelta(hours=self.leadtime)
        tp = os.path.join(self.data_dir, f"{tts.strftime('%Y-%m-%d_%H')}_0.npz")
        if os.path.exists(tp):
            tgt = normalize(np.load(tp)[self.key][CROP_SLICE,CROP_SLICE], self.key)[np.newaxis]
        else:
            tgt = np.zeros((1,128,128), dtype=np.float32)
        cur = inp[-1, self.key_idx, CROP_SLICE, CROP_SLICE]
        if self.residual: tgt = tgt - cur[np.newaxis]
        stacked = inp.reshape(-1, INPUT_SIZE, INPUT_SIZE)
        if self.return_tau: return stacked, tgt, np.float32(self.leadtime)
        return stacked, tgt

def discover_timestamps(data_dir, input_timesteps=1, leadtime_hours=48):
    files = [f for f in os.listdir(data_dir) if f.endswith(".npz")]
    ts = sorted({f[:13] for f in files})
    s = (input_timesteps - 1) * 2
    e = leadtime_hours // 6
    return ts[s:-e] if e > 0 else ts[s:]

def split_data(timestamps, mode="chrono"):
    test = [t for t in timestamps if t.startswith(TEST_YEAR)]
    rest = [t for t in timestamps if not t.startswith(TEST_YEAR)]
    if mode == "chrono":
        val = [t for t in rest if t >= CHRONO_VAL_START]
        train = [t for t in rest if t < CHRONO_VAL_START]
    else:
        train, val = train_test_split(rest, test_size=0.1, random_state=SEED)
    return sorted(train), sorted(val), sorted(test)
