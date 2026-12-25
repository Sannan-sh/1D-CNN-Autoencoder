import torch
import torch.nn as nn
import torch.nn.functional as F

from . import FRAME, FRAME_RATE
from .channel import bit_channel

#these multiply to 320 samples per frame
STRIDES = (2, 4, 5, 8)


class ResUnit(nn.Module):
    """ELU -> dilated conv -> ELU -> 1x1 conv, added back to the input."""

    def __init__(self, ch, dilation, kernel=7):
        super().__init__()
        #dilation looks further back and ahead without shrinking the sequence
        self.c1 = nn.Conv1d(ch, ch, kernel, dilation=dilation, padding=(kernel // 2) * dilation)
        self.c2 = nn.Conv1d(ch, ch, 1)

    def forward(self, x):
        #the skip connection lets the block learn just the change
        return x + self.c2(F.elu(self.c1(F.elu(x))))


class Down(nn.Module):
    """Strided conv whose output length is exactly T / stride."""

    def __init__(self, cin, cout, s):
        super().__init__()
        self.s = s
        self.conv = nn.Conv1d(cin, cout, 2 * s, stride=s)

    def forward(self, x):
        #split the padding across both ends even for odd strides
        return self.conv(F.pad(F.elu(x), (self.s // 2, self.s - self.s // 2)))


class Up(nn.Module):
    """Transposed conv whose output length is exactly L * stride."""

    def __init__(self, cin, cout, s):
        super().__init__()
        self.s = s
        self.conv = nn.ConvTranspose1d(cin, cout, 2 * s, stride=s)

    def forward(self, x):
        y = self.conv(F.elu(x))
        #trim the extra samples from the transposed conv
        return y[..., self.s // 2 : y.shape[-1] - (self.s - self.s // 2)]


class Encoder(nn.Module):
    def __init__(self, bits, ch=(16, 32, 64, 128, 256)):
        super().__init__()
        layers = [nn.Conv1d(1, ch[0], 7, padding=3)]
        #extract features before each downsampling step
        for i, s in enumerate(STRIDES):
            layers += [ResUnit(ch[i], 1), ResUnit(ch[i], 3), Down(ch[i], ch[i + 1], s)]
        #map the last set of features to one vector per frame
        layers += [ResUnit(ch[-1], 1), nn.ELU(), nn.Conv1d(ch[-1], bits, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, bits, ch=(16, 32, 64, 128, 256)):
        super().__init__()
        layers = [nn.Conv1d(bits, ch[-1], 7, padding=3), ResUnit(ch[-1], 1), ResUnit(ch[-1], 3)]
        #undo the encoder strides in reverse order
        for i, s in reversed(list(enumerate(STRIDES))):
            layers += [Up(ch[i + 1], ch[i], s), ResUnit(ch[i], 1), ResUnit(ch[i], 3)]
        #mix the features back into one audio channel
        layers += [nn.ELU(), nn.Conv1d(ch[0], 1, 7, padding=3)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


FRAME_DILATIONS = (1, 2, 4, 1, 2, 4)


class FrameEncoder(nn.Module):
    """Waveform -> one latent vector per 20 ms frame (the architecture used for all results)."""

    def __init__(self, bits, ch=512):
        super().__init__()
        #40 ms window, 20 ms hop
        self.analysis = nn.Conv1d(1, ch, 2 * FRAME, stride=FRAME)
        #combine nearby frames before compressing each one
        self.body = nn.Sequential(*[ResUnit(ch, d, 3) for d in FRAME_DILATIONS],
                                  nn.ELU(), nn.Conv1d(ch, bits, 3, padding=1))

    def forward(self, x):
        #pad both ends so we still get 50 frames per second
        return self.body(self.analysis(F.pad(x, (FRAME // 2, FRAME // 2))))


class FrameDecoder(nn.Module):
    """Mirror of FrameEncoder, ending in a learned overlap-add synthesis filterbank."""

    def __init__(self, bits, ch=512):
        super().__init__()
        #expand each compressed frame back into features
        self.body = nn.Sequential(nn.Conv1d(bits, ch, 3, padding=1),
                                  *[ResUnit(ch, d, 3) for d in FRAME_DILATIONS], nn.ELU())
        #overlapping windows add up to form the waveform
        self.synthesis = nn.ConvTranspose1d(ch, 1, 2 * FRAME, stride=FRAME)

    def forward(self, z):
        y = self.synthesis(self.body(z))
        #cut off the half frame we padded on each side
        return y[..., FRAME // 2 : y.shape[-1] - FRAME // 2]


class UniformQuantizer:
    """tanh latent in (-1, 1) -> 2**q uniform levels -> q bits per value (natural binary, MSB first)."""

    def __init__(self, q):
        self.q, self.L = q, 2 ** q

    def indices(self, t):
        #map values from -1 to 1 onto the nearest level
        return torch.round((t + 1) / 2 * (self.L - 1)).long()

    def dequantize(self, idx):
        #turn each level back into a value the decoder can use
        return idx.float() / (self.L - 1) * 2 - 1

    def quantize_ste(self, t):
        #round on the way forward but let gradients skip the rounding
        return t + (self.dequantize(self.indices(t)) - t).detach()

    def to_symbols(self, idx):
        """(B, C, L) indices -> (B, C*q, L) BPSK symbols in {-1, +1} (bit 1 -> -1)."""
        B, C, n = idx.shape
        #read each index one bit at a time starting with the highest bit
        shifts = torch.arange(self.q - 1, -1, -1, device=idx.device).view(1, 1, -1, 1)
        bits = (idx.unsqueeze(2) >> shifts) & 1
        return (1 - 2 * bits).float().reshape(B, C * self.q, n)

    def from_symbols(self, sym):
        B, Cq, n = sym.shape
        #negative symbols are ones, group q bits per value
        bits = (sym.reshape(B, Cq // self.q, self.q, n) < 0).long()
        #use powers of two to rebuild each index
        weights = (2 ** torch.arange(self.q - 1, -1, -1, device=sym.device)).view(1, 1, -1, 1)
        return (bits * weights).sum(2)


class SpeechAE(nn.Module):
    """Encoder -> tanh latent (dims per frame) -> q-bit uniform quantizer -> BPSK bits
    -> noisy channel -> dequantize -> decoder.  Bitrate = dims * q * 50 frames/s."""

    def __init__(self, kbps=8.0, channels=(512,), arch="frame", qbits=4):
        super().__init__()
        self.kbps = kbps
        self.bits = int(round(kbps * 1000 / FRAME_RATE))  #bits per frame
        #at 8 kbps we get 160 bits per frame, enough for 40 four-bit values
        assert self.bits % qbits == 0
        self.dims = self.bits // qbits
        self.quant = UniformQuantizer(qbits)
        #frame uses one big stride, deep gets there in stages
        if arch == "frame":
            self.encoder = FrameEncoder(self.dims, channels[0])
            self.decoder = FrameDecoder(self.dims, channels[0])
        elif arch == "deep":
            self.encoder = Encoder(self.dims, channels)
            self.decoder = Decoder(self.dims, channels)
        else:
            raise ValueError(arch)
        self.config = dict(kbps=kbps, channels=list(channels), arch=arch, qbits=qbits)

    def encode(self, x):
        """x: (B, 1, T), T a multiple of 320 -> transmitted BPSK symbols (B, bits, T/320) in {-1, +1}."""
        return self.quant.to_symbols(self.quant.indices(torch.tanh(self.encoder(x))))

    def decode(self, sym):
        """received symbols (hard decisions) -> waveform."""
        return torch.tanh(self.decoder(self.quant.dequantize(self.quant.from_symbols(sym))))

    def forward(self, x, snr_db=None, rayleigh=None, generator=None, hard=True):
        #keep the encoder output inside the quantizer range
        t = torch.tanh(self.encoder(x))
        if not hard:  #skip quantization for now
            return torch.tanh(self.decoder(t))
        #train with rounded values even on a clean channel
        q = self.quant.quantize_ste(t)
        if snr_db is not None:
            #default to awgn if no fading mask was passed in
            if rayleigh is None:
                rayleigh = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
            #simulate bit errors outside the gradient calculation
            with torch.no_grad():
                sym = self.quant.to_symbols(self.quant.indices(t))
                rx = self.quant.dequantize(self.quant.from_symbols(bit_channel(sym, snr_db, rayleigh, generator)))
            q = q + (rx - q).detach()  #use the noisy values but pass gradients straight through
        return torch.tanh(self.decoder(q))


def load_model(path, map_location="cpu"):
    ck = torch.load(path, map_location=map_location, weights_only=False)
    #rebuild the same architecture before loading the weights
    cfg = ck["config"]
    m = SpeechAE(cfg["kbps"], tuple(cfg["channels"]), cfg.get("arch", "frame"), cfg.get("qbits", 4))
    m.load_state_dict(ck["model"])
    return m.eval()
