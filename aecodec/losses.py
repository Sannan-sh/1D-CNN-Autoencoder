import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiResSTFTLoss(nn.Module):
    def __init__(self, resolutions=((256, 64), (512, 128), (1024, 256), (2048, 512)), eps=1e-4):
        super().__init__()
        self.res = resolutions
        self.eps = eps  #keeps quiet bins from taking over the log loss
        #reuse one hann window per fft size
        for n, _ in resolutions:
            self.register_buffer(f"win{n}", torch.hann_window(n), persistent=False)

    def _mag(self, x, n, hop):
        #only the magnitude matters for this loss
        X = torch.stft(x, n, hop, window=getattr(self, f"win{n}"), return_complex=True)
        return X.abs().clamp_min(self.eps)

    def forward(self, est, ref):
        est, ref = est.squeeze(1), ref.squeeze(1)
        loss = 0.0
        #short windows catch quick changes, longer ones separate nearby frequencies
        for n, hop in self.res:
            E, R = self._mag(est, n, hop), self._mag(ref, n, hop)
            #scale the error by the size of the reference spectrum
            sc = torch.linalg.norm(R - E, dim=(1, 2)) / torch.linalg.norm(R, dim=(1, 2)).clamp_min(1e-7)
            #log magnitude gives quieter frequencies more weight
            lm = F.l1_loss(torch.log(E), torch.log(R))
            loss = loss + sc.mean() + lm
        return loss / len(self.res)


class CodecLoss(nn.Module):
    def __init__(self, mse_weight=1000.0):
        super().__init__()
        self.stft = MultiResSTFTLoss()
        self.w = mse_weight

    def forward(self, est, ref):
        #compare the samples directly and their spectra at multiple scales
        mse = F.mse_loss(est, ref)
        stft = self.stft(est, ref)
        return stft + self.w * mse, {"mse": mse.item(), "stft": stft.item()}
