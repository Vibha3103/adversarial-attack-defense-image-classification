import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import torchvision
import math
from PIL import Image

# Device and optional attacks
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
try:
    import torchattacks  # type: ignore
    HAS_TORCHATTACKS = True
except Exception:
    HAS_TORCHATTACKS = False

# Preprocessing and helpers
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
clf_preprocess = transforms.Compose([
    transforms.Resize(256, interpolation=InterpolationMode.BICUBIC, antialias=True),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])
inv_to_pil = transforms.ToPILImage()

# Classifier
clf_weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
classifier = torchvision.models.resnet18(weights=clf_weights).to(DEVICE).eval()
imagenet_labels = clf_weights.meta.get("categories", None)

class WrappedClassifier(nn.Module):
    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x01.shape
        if h != 256 or w != 256:
            x = F.interpolate(x01, size=(256, 256), mode="bicubic", align_corners=False, antialias=True)
        else:
            x = x01
        top = (256 - 224) // 2
        left = (256 - 224) // 2
        x = x[:, :, top:top+224, left:left+224]
        x = (x - self.mean) / self.std
        return self.base(x)


def run_attack(x_01_bchw, attack_name: str, eps=8/255, alpha=2/255, steps=10):
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be an integer >= 1")
    if eps < 0 or eps > 1:
        raise ValueError("eps must be in [0,1]")
    if alpha <= 0:
        raise ValueError("alpha must be > 0")
    if not torch.is_floating_point(x_01_bchw):
        x_01_bchw = x_01_bchw.float()
    x_01_bchw = x_01_bchw.to(DEVICE).clamp(0,1)
    if x_01_bchw.ndim != 4 or x_01_bchw.shape[1] != 3:
        raise ValueError("input must be BCHW with 3 channels")
    if not HAS_TORCHATTACKS:
        return x_01_bchw.clone()
    if x_01_bchw.shape[-1] != 256 or x_01_bchw.shape[-2] != 256:
        x_01_bchw = F.interpolate(x_01_bchw, size=(256,256), mode="bicubic", align_corners=False, antialias=True)
    wrapped = WrappedClassifier(classifier).to(DEVICE).eval()
    with torch.no_grad():
        pred = wrapped(x_01_bchw).argmax(dim=1)
    if attack_name == "FGSM":
        atk = torchattacks.FGSM(wrapped, eps=eps)
    elif attack_name == "PGD":
        atk = torchattacks.PGD(wrapped, eps=eps, alpha=alpha, steps=steps)
    else:
        atk = torchattacks.BIM(wrapped, eps=eps, alpha=alpha, steps=steps)
    adv_01 = atk(x_01_bchw, pred)
    adv_01 = adv_01.clamp(0,1)
    return adv_01


def predict_label(x_01_bchw):
    x_norm = clf_preprocess(inv_to_pil(x_01_bchw.squeeze(0))).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(classifier(x_norm), dim=1)
        conf, idx = probs.max(dim=1)
    name = imagenet_labels[idx.item()] if imagenet_labels else str(idx.item())
    return name, conf.item()


def psnr(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> float:
    mse = torch.mean((x - y) ** 2).item()
    return 10.0 * math.log10(1.0 / (mse + eps))


def ssim(x: torch.Tensor, y: torch.Tensor) -> float:
    if x.ndim != 4 or y.ndim != 4:
        raise ValueError("inputs must be BCHW")
    x = x.to(torch.float32)
    y = y.to(torch.float32)
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    window_size = 11
    sigma = 1.5
    coords = torch.arange(window_size, dtype=torch.float32, device=x.device) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = (g / g.sum()).view(1, 1, -1)
    kx = g
    ky = g.transpose(2, 1)
    def conv(img):
        c = F.conv2d(img, kx.expand(img.size(1), 1, 1, window_size), padding=(0, window_size//2), groups=img.size(1))
        c = F.conv2d(c, ky.expand(img.size(1), 1, window_size, 1), padding=(window_size//2, 0), groups=img.size(1))
        return c
    mu_x = conv(x)
    mu_y = conv(y)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sigma_x2 = conv(x * x) - mu_x2
    sigma_y2 = conv(y * y) - mu_y2
    sigma_xy = conv(x * y) - mu_xy
    num = (2 * mu_xy + C1) * (2 * sigma_xy + C2)
    den = (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)
    s = (num / den).mean().item()
    return s
