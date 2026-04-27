
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from skimage.metrics import structural_similarity as skimage_ssim


def calculate_metrics(tgt, pred):
    x_t, x_p = tgt.flatten(), pred.flatten()
    diff = x_p - x_t
    mse = np.mean(diff**2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(diff))
    bias = np.mean(diff)
    ss_res = np.sum(diff**2)
    ss_tot = np.sum((x_t - x_t.mean())**2)
    r2 = 1 - ss_res/ss_tot if ss_tot > 0 else np.nan
    try:
        ssim_val = skimage_ssim(pred, tgt, data_range=tgt.max()-tgt.min())
    except Exception:
        ssim_val = np.nan
    nrmse = rmse / x_t.mean() if x_t.mean() != 0 else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(x_t != 0, x_p / x_t, np.nan)
    valid = ~np.isnan(ratio)
    fac2 = np.mean((ratio[valid] >= 0.5) & (ratio[valid] <= 2.0)) if valid.any() else np.nan
    return dict(rmse=rmse, mae=mae, bias=bias, r2=r2, ssim=ssim_val, nrmse=nrmse, fac2=fac2)


def skill_score(rmse_model, rmse_baseline):
    if rmse_baseline == 0: return np.nan
    return 1.0 - rmse_model / rmse_baseline


def persistence_rmse(current_pm, target_pm):
    return np.sqrt(np.mean((current_pm - target_pm)**2))


def compute_all_metrics(pred, tgt, current_pm=None):
    m = calculate_metrics(tgt, pred)
    if current_pm is not None:
        p_rmse = persistence_rmse(current_pm, tgt)
        m["persistence_rmse"] = p_rmse
        m["skill_score"] = skill_score(m["rmse"], p_rmse)
    return m
