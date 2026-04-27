import math, torch, torch.nn as nn, torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, ic, oc, mc=None):
        super().__init__()
        mc = mc or oc
        self.double_conv = nn.Sequential(
            nn.Conv2d(ic,mc,3,padding=1,bias=False), nn.BatchNorm2d(mc), nn.ReLU(inplace=True),
            nn.Conv2d(mc,oc,3,padding=1,bias=False), nn.BatchNorm2d(oc), nn.ReLU(inplace=True))
    def forward(self, x): return self.double_conv(x)

class Down(nn.Module):
    def __init__(self, ic, oc):
        super().__init__()
        self.block = nn.Sequential(nn.MaxPool2d(2), DoubleConv(ic, oc))
    def forward(self, x): return self.block(x)

class Up(nn.Module):
    def __init__(self, ic, oc, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(ic, oc, ic//2)
        else:
            self.up = nn.ConvTranspose2d(ic//2, ic//2, 2, stride=2)
            self.conv = DoubleConv(ic, oc)
    def forward(self, x1, x2):
        x1 = self.up(x1)
        dy, dx = x2.size(2)-x1.size(2), x2.size(3)-x1.size(3)
        x1 = F.pad(x1, [dx//2, dx-dx//2, dy//2, dy-dy//2])
        return self.conv(torch.cat([x2, x1], 1))

class SinEmb(nn.Module):
    def __init__(self, d=64):
        super().__init__(); self.d = d
    def forward(self, tau):
        h = self.d//2
        fr = torch.exp(-math.log(10000.0)*torch.arange(h, device=tau.device)/h)
        a = tau.unsqueeze(-1)*fr.unsqueeze(0)
        return torch.cat([torch.sin(a), torch.cos(a)], -1)

class FiLM(nn.Module):
    def __init__(self, nf, cd=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cd, nf*2), nn.SiLU(), nn.Linear(nf*2, nf*2))
    def forward(self, x, c):
        g, b = self.net(c).chunk(2, -1)
        return (1+g.unsqueeze(-1).unsqueeze(-1))*x + b.unsqueeze(-1).unsqueeze(-1)

class UNet2D(nn.Module):
    def __init__(self, in_ch, out_ch, features=(16,32,64,128,256), bilinear=True,
                 use_tanh=True, use_film=False, film_dim=64):
        super().__init__()
        self.use_tanh, self.use_film = use_tanh, use_film
        f1,f2,f3,f4,f5 = features
        self.inc = DoubleConv(in_ch, f1)
        self.d1,self.d2,self.d3,self.d4,self.d5 = Down(f1,f2),Down(f2,f3),Down(f3,f4),Down(f4,f5),Down(f5,f5)
        self.u1,self.u2,self.u3,self.u4,self.u5 = Up(f5+f5,f4,bilinear),Up(f4+f4,f3,bilinear),Up(f3+f3,f2,bilinear),Up(f2+f2,f1,bilinear),Up(f1+f1,f1,bilinear)
        self.outc = nn.Conv2d(f1, out_ch, 1)
        self.act = nn.Tanh() if use_tanh else nn.Identity()
        if use_film:
            self.te = SinEmb(film_dim)
            self.fm1,self.fm2,self.fm3,self.fm4,self.fm5 = FiLM(f4,film_dim),FiLM(f3,film_dim),FiLM(f2,film_dim),FiLM(f1,film_dim),FiLM(f1,film_dim)

    def forward(self, x, tau=None):
        if x.dim()==5: B,T,C,H,W=x.size(); x=x.view(B,T*C,H,W)
        x1=self.inc(x); x2=self.d1(x1); x3=self.d2(x2); x4=self.d3(x3); x5=self.d4(x4); x6=self.d5(x5)
        if self.use_film:
            c=self.te(tau.float())
            u=self.fm1(self.u1(x6,x5),c); u=self.fm2(self.u2(u,x4),c); u=self.fm3(self.u3(u,x3),c); u=self.fm4(self.u4(u,x2),c); u=self.fm5(self.u5(u,x1),c)
        else:
            u=self.u1(x6,x5); u=self.u2(u,x4); u=self.u3(u,x3); u=self.u4(u,x2); u=self.u5(u,x1)
        return self.act(self.outc(u))[...,64:192,64:192]

def count_parameters(m):
    n=sum(p.numel() for p in m.parameters() if p.requires_grad)
    return f"{n/1e6:.2f}M" if n>=1e6 else f"{n/1e3:.1f}K"
