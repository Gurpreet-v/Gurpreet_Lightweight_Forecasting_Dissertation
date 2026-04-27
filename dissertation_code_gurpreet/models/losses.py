
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from piq import ssim as piq_ssim
    HAS_PIQ = True
except ImportError:
    HAS_PIQ = False

try:
    from piq import multi_scale_ssim as piq_ms_ssim
    HAS_MS_SSIM = True
except ImportError:
    HAS_MS_SSIM = False


def _normalize_to_01(pred, target):
    all_vals = torch.cat([pred, target])
    vmin, vmax = all_vals.min(), all_vals.max()
    drange = vmax - vmin
    if drange < 1e-8:
        return pred, target, False
    return (pred - vmin)/drange, (target - vmin)/drange, True


def ssim_loss(pred, target):
    if not HAS_PIQ:
        return torch.tensor(0.0, device=pred.device)
    p, t, ok = _normalize_to_01(pred, target)
    if not ok:
        return torch.tensor(0.0, device=pred.device)
    return 1.0 - piq_ssim(p, t, data_range=1.0)


def ms_ssim_loss(pred, target):
    if not HAS_MS_SSIM:
        return ssim_loss(pred, target)
    p, t, ok = _normalize_to_01(pred, target)
    if not ok:
        return torch.tensor(0.0, device=pred.device)
    _, _, H, W = pred.shape
    mn = min(H, W)
    n_scales = 5 if mn >= 161 else (4 if mn >= 81 else (3 if mn >= 41 else 2))
    sw = torch.ones(n_scales, device=pred.device) / n_scales
    return 1.0 - piq_ms_ssim(p, t, data_range=1.0, scale_weights=sw, kernel_size=11)


def spectral_loss(pred, target):
    fp = torch.fft.rfft2(pred, norm="ortho")
    ft = torch.fft.rfft2(target, norm="ortho")
    return F.l1_loss(torch.log1p(fp.abs()), torch.log1p(ft.abs()))


def gradient_loss(pred, target):
    sx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=pred.dtype, device=pred.device).unsqueeze(0).unsqueeze(0)/4.0
    sy = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=pred.dtype, device=pred.device).unsqueeze(0).unsqueeze(0)/4.0
    return (F.mse_loss(F.conv2d(pred,sx,padding=1), F.conv2d(target,sx,padding=1)) +
            F.mse_loss(F.conv2d(pred,sy,padding=1), F.conv2d(target,sy,padding=1)))


def charbonnier_loss(pred, target, eps=1e-6):
    return torch.mean(torch.sqrt((pred - target)**2 + eps**2))


class PMForecastLoss(nn.Module):
    def __init__(self, alpha=0.85, delta=1.0, residual=True,
                 use_ms_ssim=False, use_spectral=False, use_gradient=False,
                 use_charbonnier=False, w_spec=0.1, w_grad=0.05,
                 use_learnable_weights=False):
        super().__init__()
        self.alpha = alpha
        self.delta = delta
        self.residual = residual
        self.use_ms_ssim = use_ms_ssim
        self.use_spectral = use_spectral
        self.use_gradient = use_gradient
        self.use_charbonnier = use_charbonnier
        self.w_spec = w_spec
        self.w_grad = w_grad
        self.use_learnable_weights = use_learnable_weights
        if use_learnable_weights:
            n = 2 + int(use_spectral) + int(use_gradient)
            self.log_vars = nn.Parameter(torch.zeros(n))

    def _pixel(self, p, t):
        if self.use_charbonnier:
            return charbonnier_loss(p, t) / torch.mean(torch.abs(t)).clamp(min=1e-8)
        diff = p - t
        ad = torch.abs(diff)
        huber = torch.where(ad < self.delta, 0.5*diff**2, self.delta*(ad - 0.5*self.delta))
        return torch.sqrt(huber.mean()) / torch.mean(torch.abs(t)).clamp(min=1e-8)

    def _struct(self, p, t):
        return ms_ssim_loss(p, t) if self.use_ms_ssim else ssim_loss(p, t)

    def forward(self, pred, target, input_pm=None):
        if self.residual and input_pm is not None:
            at, ap = input_pm + target, input_pm + pred
        else:
            at, ap = target, pred
        terms = [self._pixel(ap, at), self._struct(ap, at)]
        weights = [self.alpha, 1.0 - self.alpha]
        if self.use_spectral:
            terms.append(spectral_loss(ap, at)); weights.append(self.w_spec)
        if self.use_gradient:
            terms.append(gradient_loss(ap, at)); weights.append(self.w_grad)
        if self.use_learnable_weights:
            loss = sum(torch.exp(-2*self.log_vars[i])*t/2 + self.log_vars[i] for i,t in enumerate(terms))
        else:
            loss = sum(w*t for w,t in zip(weights, terms))
        return loss

    def summary_str(self):
        parts = ["Charbonnier" if self.use_charbonnier else "Huber"]
        parts.append("MS-SSIM" if self.use_ms_ssim else "SSIM")
        if self.use_spectral: parts.append(f"Spectral({self.w_spec})")
        if self.use_gradient: parts.append(f"Gradient({self.w_grad})")
        if self.use_learnable_weights: parts.append("LearnableW")
        return " + ".join(parts)
