from models.generator import UNetGenerator
from PIL import Image
import torch
import torchvision.transforms as transforms

device = "cuda" if torch.cuda.is_available() else "cpu"
G = UNetGenerator().to(device)
G.load_state_dict(torch.load("checkpoints/generator.pth", map_location=device))
G.eval()

transform = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.ToTensor()
])

img = transform(Image.open("data/val/image1.png")).unsqueeze(0).to(device)
with torch.no_grad():
    restored = G(img).cpu().squeeze(0)
restored = transforms.ToPILImage()(restored)
restored.save("restored_output.png")
print("✅ Restored image saved as restored_output.png")
