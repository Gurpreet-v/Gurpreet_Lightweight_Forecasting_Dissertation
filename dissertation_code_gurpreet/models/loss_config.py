
def add_loss_args(parser):
    g = parser.add_argument_group("Loss function")
    g.add_argument("--use-ms-ssim", action="store_true")
    g.add_argument("--use-spectral", action="store_true")
    g.add_argument("--use-gradient", action="store_true")
    g.add_argument("--use-charbonnier", action="store_true")
    g.add_argument("--use-learnable-weights", action="store_true")
    g.add_argument("--w-spec", type=float, default=0.1)
    g.add_argument("--w-grad", type=float, default=0.05)
    return parser

def build_loss(args):
    from models.losses import PMForecastLoss
    c = PMForecastLoss(
        residual=args.residual,
        use_ms_ssim=getattr(args, "use_ms_ssim", False),
        use_spectral=getattr(args, "use_spectral", False),
        use_gradient=getattr(args, "use_gradient", False),
        use_charbonnier=getattr(args, "use_charbonnier", False),
        w_spec=getattr(args, "w_spec", 0.1),
        w_grad=getattr(args, "w_grad", 0.05),
        use_learnable_weights=getattr(args, "use_learnable_weights", False),
    )
    c.alpha = 1.0 - args.ssim_weight
    return c

def loss_tag(args):
    """Short tag for filenames when loss upgrades are active."""
    parts = []
    if getattr(args, "use_ms_ssim", False): parts.append("msssim")
    if getattr(args, "use_spectral", False): parts.append("spec")
    if getattr(args, "use_gradient", False): parts.append("grad")
    if getattr(args, "use_charbonnier", False): parts.append("charb")
    if getattr(args, "use_learnable_weights", False): parts.append("lw")
    return "_".join(parts) if parts else ""
