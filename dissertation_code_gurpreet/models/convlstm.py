import math, torch, torch.nn as nn, torch.nn.functional as F

class ConvLSTMCell(nn.Module):
    def __init__(self, ic, hc, ks=3):
        super().__init__()
        self.hc = hc
        self.conv = nn.Conv2d(ic+hc, 4*hc, ks, padding=ks//2, bias=True)
        self.ln = nn.GroupNorm(1, hc)
    def forward(self, x, h, c):
        gates = self.conv(torch.cat([x, h], 1))
        i,f,g,o = gates.chunk(4, 1)
        i,f,g,o = torch.sigmoid(i), torch.sigmoid(f), torch.tanh(g), torch.sigmoid(o)
        c = f*c + i*g
        h = o*torch.tanh(self.ln(c))
        return h, c
    def init_hidden(self, B, H, W, dev):
        return (torch.zeros(B,self.hc,H,W,device=dev), torch.zeros(B,self.hc,H,W,device=dev))

class ConvLSTM(nn.Module):
    def __init__(self, ic, hdims, ks=3):
        super().__init__()
        self.cells = nn.ModuleList()
        for i,h in enumerate(hdims):
            self.cells.append(ConvLSTMCell(ic if i==0 else hdims[i-1], h, ks))
    def forward(self, x, states=None):
        B,T,_,H,W = x.size()
        if states is None:
            states = [c.init_hidden(B,H,W,x.device) for c in self.cells]
        cur = x
        final = []
        for li, cell in enumerate(self.cells):
            h, c = states[li]
            outs = []
            for t in range(T):
                h, c = cell(cur[:,t], h, c)
                outs.append(h)
            final.append((h, c))
            cur = torch.stack(outs, 1)
        return final[-1]

class DoubleConv(nn.Module):
    def __init__(self, ic, oc, mc=None):
        super().__init__()
        mc = mc or oc
        self.block = nn.Sequential(
            nn.Conv2d(ic,mc,3,padding=1,bias=False), nn.BatchNorm2d(mc), nn.ReLU(True),
            nn.Conv2d(mc,oc,3,padding=1,bias=False), nn.BatchNorm2d(oc), nn.ReLU(True))
    def forward(self, x): return self.block(x)

class Down(nn.Module):
    def __init__(self, ic, oc):
        super().__init__()
        self.block = nn.Sequential(nn.MaxPool2d(2), DoubleConv(ic, oc))
    def forward(self, x): return self.block(x)

class Up(nn.Module):
    def __init__(self, ic, oc, bilinear=True):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2,mode="bilinear",align_corners=True) if bilinear else nn.ConvTranspose2d(ic//2,ic//2,2,stride=2)
        self.conv = DoubleConv(ic, oc, ic//2 if bilinear else None)
    def forward(self, x, skip):
        x = self.up(x)
        dy,dx = skip.size(2)-x.size(2), skip.size(3)-x.size(3)
        x = F.pad(x, [dx//2, dx-dx//2, dy//2, dy-dy//2])
        return self.conv(torch.cat([skip, x], 1))

class AttentionGate(nn.Module):
    def __init__(self, gc, sc):
        super().__init__()
        ic = sc//2
        self.wg = nn.Conv2d(gc, ic, 1, bias=False)
        self.ws = nn.Conv2d(sc, ic, 1, bias=False)
        self.psi = nn.Sequential(nn.ReLU(True), nn.Conv2d(ic, 1, 1, bias=False), nn.Sigmoid())
    def forward(self, g, s):
        gp = self.wg(g); sp = self.ws(s)
        if gp.shape[2:]!=sp.shape[2:]: gp=F.interpolate(gp,size=sp.shape[2:],mode="bilinear",align_corners=True)
        return s * self.psi(gp+sp)

class SinEmb(nn.Module):
    def __init__(self, d=64):
        super().__init__(); self.d=d
    def forward(self, tau):
        h=self.d//2; fr=torch.exp(-math.log(10000.0)*torch.arange(h,device=tau.device)/h)
        a=tau.unsqueeze(-1)*fr.unsqueeze(0); return torch.cat([torch.sin(a),torch.cos(a)],-1)

class FiLM(nn.Module):
    def __init__(self, nf, cd=64):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(cd,nf*2),nn.SiLU(),nn.Linear(nf*2,nf*2))
    def forward(self, x, c):
        g,b=self.net(c).chunk(2,-1)
        return (1+g.unsqueeze(-1).unsqueeze(-1))*x+b.unsqueeze(-1).unsqueeze(-1)

class ConvLSTMForecaster(nn.Module):
    def __init__(self, in_ch=10, out_ch=1, enc=(32,64,128,256), hidden_dims=[64,64],
                 ks=3, bilinear=True, use_tanh=True, use_film=False, use_attention=False, film_dim=64):
        super().__init__()
        self.use_tanh, self.use_film, self.use_attention = use_tanh, use_film, use_attention
        e1,e2,e3,e4 = enc
        self.inc=DoubleConv(in_ch,e1); self.d1=Down(e1,e2); self.d2=Down(e2,e3); self.d3=Down(e3,e4)
        self.lstm=ConvLSTM(e4, hidden_dims, ks)
        self.bridge=DoubleConv(hidden_dims[-1], e4)
        self.u1=Up(e4+e3,e3,bilinear); self.u2=Up(e3+e2,e2,bilinear); self.u3=Up(e2+e1,e1,bilinear)
        self.outc=nn.Conv2d(e1,out_ch,1); self.act=nn.Tanh() if use_tanh else nn.Identity()
        if use_attention:
            self.a1=AttentionGate(e4,e3); self.a2=AttentionGate(e3,e2); self.a3=AttentionGate(e2,e1)
        if use_film:
            self.te=SinEmb(film_dim); self.f1=FiLM(e3,film_dim); self.f2=FiLM(e2,film_dim); self.f3=FiLM(e1,film_dim)

    def forward(self, x, tau=None):
        B,T,C,H,W = x.size()
        bseq = []
        for t in range(T):
            s1=self.inc(x[:,t]); s2=self.d1(s1); s3=self.d2(s2); s4=self.d3(s3)
            bseq.append(s4)
            if t==T-1: sk1,sk2,sk3 = s1,s2,s3
        bseq = torch.stack(bseq, 1)
        h,_ = self.lstm(bseq)
        z = self.bridge(h)
        cond = self.te(tau.float()) if self.use_film else None
        if self.use_attention: sk3=self.a1(z,sk3)
        d=self.u1(z,sk3)
        if self.use_film: d=self.f1(d,cond)
        if self.use_attention: sk2=self.a2(d,sk2)
        d=self.u2(d,sk2)
        if self.use_film: d=self.f2(d,cond)
        if self.use_attention: sk1=self.a3(d,sk1)
        d=self.u3(d,sk1)
        if self.use_film: d=self.f3(d,cond)
        return self.act(self.outc(d))[...,64:192,64:192]

def count_parameters(m):
    n=sum(p.numel() for p in m.parameters() if p.requires_grad)
    return f"{n/1e6:.2f}M" if n>=1e6 else f"{n/1e3:.1f}K"
