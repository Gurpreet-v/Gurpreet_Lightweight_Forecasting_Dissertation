import os, argparse

DATA_DIR = os.environ.get("PM48_DATA_DIR", "../../data")
RESULTS_DIR = "./results"
CHECKPOINTS_DIR = "./checkpoints"
PLOTS_DIR = "./plots"
AURORA_DIR = "../../india_centric_aurora"
INPUT_SIZE = 256
OUTPUT_SIZE = 128
CROP_SLICE = slice(64, 192)

FEATURES = {0: ["d2m","lsm","msl","pm1","pm10","pm2p5","t2m","u10","v10","z"]}
ALL_PM_KEYS = ["pm1","pm2p5","pm10"]
NUM_CHANNELS = 10

CHANNEL_RANGES = {
    "d2m":(207.47444,305.9109), "lsm":(0.0,1.0), "msl":(94235.875,107080.56),
    "pm1":(0.0,8.382739e-06), "pm10":(0.0,3.922431e-05), "pm2p5":(0.0,1.0603397e-05),
    "t2m":(208.26045,325.4682), "u10":(-38.362396,35.20401), "v10":(-33.733612,41.806244),
    "z":(-4984.7656,55513.16),
}

LEADTIME_PRESETS = {
    6:  dict(input_timesteps=1, features_enc=(16,32,64,128,256),  use_tanh=True,  ssim_weight=0.30, lr=1e-3, residual=True),
    12: dict(input_timesteps=1, features_enc=(16,32,64,128,256),  use_tanh=True,  ssim_weight=0.30, lr=1e-3, residual=True),
    18: dict(input_timesteps=2, features_enc=(16,32,64,128,256),  use_tanh=True,  ssim_weight=0.25, lr=7e-4, residual=True),
    24: dict(input_timesteps=2, features_enc=(32,64,128,256,512), use_tanh=False, ssim_weight=0.20, lr=5e-4, residual=True),
    36: dict(input_timesteps=4, features_enc=(32,64,128,256,512), use_tanh=False, ssim_weight=0.15, lr=5e-4, residual=False),
    48: dict(input_timesteps=4, features_enc=(32,64,128,256,512), use_tanh=False, ssim_weight=0.15, lr=5e-4, residual=False),
}
ALL_LEADTIMES = sorted(LEADTIME_PRESETS.keys())

SEED = 42; EPOCHS = 300; BATCH_SIZE = 16; ACCUMULATION_STEPS = 4
WEIGHT_DECAY = 5e-4; GRAD_CLIP = 0.5; PATIENCE = 30; WARMUP_EPOCHS = 5
NUM_WORKERS = 12; TEST_YEAR = "2024-"; CHRONO_VAL_START = "2023-04"

SEASONS = {"winter":[12,1,2],"pre_monsoon":[3,4,5],"monsoon":[6,7,8,9],"post_monsoon":[10,11]}


def get_parser(desc="PM48 U-Net"):
    pa = argparse.ArgumentParser(description=desc)
    pa.add_argument("--key", type=str, default="pm2p5", choices=ALL_PM_KEYS)
    pa.add_argument("--leadtime", type=int, default=6, choices=ALL_LEADTIMES)
    pa.add_argument("--input-timesteps", type=int, default=None)
    pa.add_argument("--epochs", type=int, default=EPOCHS)
    pa.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    pa.add_argument("--lr", type=float, default=None)
    pa.add_argument("--data-dir", type=str, default=DATA_DIR)
    pa.add_argument("--results-dir", type=str, default=RESULTS_DIR)
    pa.add_argument("--ckpt-dir", type=str, default=CHECKPOINTS_DIR)
    pa.add_argument("--split", type=str, default="chrono", choices=["chrono","random"])
    pa.add_argument("--residual", type=int, default=None, choices=[0,1])
    pa.add_argument("--use-film", action="store_true")
    pa.add_argument("--features", type=str, default=None)
    pa.add_argument("--tag", type=str, default="", help="Extra tag appended to run name")
    pa.add_argument("--seed", type=int, default=SEED)
    pa.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    from models.loss_config import add_loss_args
    add_loss_args(pa)
    return pa


def resolve_config(args):
    preset = LEADTIME_PRESETS[args.leadtime]
    if args.input_timesteps is None: args.input_timesteps = preset["input_timesteps"]
    if args.lr is None: args.lr = preset["lr"]
    if args.residual is None: args.residual = preset["residual"]
    else: args.residual = bool(args.residual)
    if args.features is None: args.features_enc = preset["features_enc"]
    else: args.features_enc = tuple(int(x) for x in args.features.split(","))
    args.use_tanh = preset["use_tanh"]
    args.ssim_weight = preset["ssim_weight"]
    args.in_channels = NUM_CHANNELS * args.input_timesteps
    args.out_channels = 1
    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    return args


def run_name(args):
    from models.loss_config import loss_tag
    lt = loss_tag(args)
    name = f"unet_{args.key}_{args.leadtime}h_t{args.input_timesteps}"
    if args.use_film: name += "_film"
    if not args.residual: name += "_direct"
    if lt: name += f"_{lt}"
    if args.tag: name += f"_{args.tag}"
    return name
