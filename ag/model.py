"""Yoğunluk haritasıyla ekmek sayan küçük U-Net benzeri PyTorch ağı."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ag import HARITA_OLCEK, SAYIM_AGIRLIK, VARSAYILAN_MODEL_YOLU


def _blok(giris: int, cikis: int, genisleme: int = 1) -> nn.Sequential:
    """İki adet 3x3 evrişim, toplu normalizasyon ve ReLU bloğu kurar."""
    return nn.Sequential(
        nn.Conv2d(giris, cikis, 3, padding=1, bias=False),
        nn.BatchNorm2d(cikis),
        nn.ReLU(inplace=True),
        nn.Conv2d(cikis, cikis, 3, padding=genisleme, dilation=genisleme, bias=False),
        nn.BatchNorm2d(cikis),
        nn.ReLU(inplace=True),
    )


class YogunlukAgi(nn.Module):
    """6 kanallı (görüntü + boş tepsi) girdiden yoğunluk haritası üretir."""

    def __init__(self) -> None:
        super().__init__()
        self.kod1 = _blok(6, 16)
        self.kod2 = _blok(16, 32)
        self.kod3 = _blok(32, 48)
        self.kod4 = _blok(48, 64)
        self.dip = _blok(64, 96, genisleme=2)
        self.havuz = nn.MaxPool2d(2)
        self.coz1 = _blok(96 + 64, 64)
        self.coz2 = _blok(64 + 48, 48)
        self.cikis = nn.Conv2d(48, 1, kernel_size=1)
        nn.init.constant_(self.cikis.bias, 0.05)  # Başlangıçta ölü ReLU'yu önler

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 6, 256, 384) girdiden (B, 1, 64, 96) yoğunluk haritası döndürür."""
        k1 = self.kod1(x)
        k2 = self.kod2(self.havuz(k1))
        k3 = self.kod3(self.havuz(k2))
        k4 = self.kod4(self.havuz(k3))
        d = self.dip(self.havuz(k4))
        u1 = F.interpolate(d, size=k4.shape[2:], mode="bilinear", align_corners=False)
        c1 = self.coz1(torch.cat([u1, k4], dim=1))
        u2 = F.interpolate(c1, size=k3.shape[2:], mode="bilinear", align_corners=False)
        c2 = self.coz2(torch.cat([u2, k3], dim=1))
        return F.relu(self.cikis(c2)) / HARITA_OLCEK


def kayip_hesapla(
    tahmin: torch.Tensor, hedef: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ölçekli harita MSE kaybı ve toplam sayım Smooth L1 kaybını birleştirir."""
    harita_kaybi = F.mse_loss(tahmin * HARITA_OLCEK, hedef * HARITA_OLCEK)
    sayim_kaybi = F.smooth_l1_loss(
        tahmin.sum(dim=(1, 2, 3)), hedef.sum(dim=(1, 2, 3))
    )
    toplam = harita_kaybi + SAYIM_AGIRLIK * sayim_kaybi
    return toplam, harita_kaybi, sayim_kaybi


def model_yukle(yol: str = VARSAYILAN_MODEL_YOLU, cihaz: str = "cpu") -> YogunlukAgi:
    """Kaydedilmiş ağırlıkları yükleyip değerlendirme modunda modeli döndürür."""
    kayit = torch.load(yol, map_location=cihaz, weights_only=True)
    model = YogunlukAgi()
    model.load_state_dict(kayit["agirliklar"])
    model.to(cihaz)
    model.eval()
    return model
