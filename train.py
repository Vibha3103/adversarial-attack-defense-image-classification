import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, utils
from torch.utils.data import DataLoader
from models.generator import UNetGenerator
from models.discriminator import PatchDiscriminator
from tqdm import tqdm

# ====================================
# 1️⃣ CONFIGURATION
# ====================================
parser = argparse.ArgumentParser(description="Train Pix2Pix generator (adv -> clean)")
parser.add_argument("--data_dir", type=str, default="./pix2pix_data/train", help="Root dir containing adv/ and clean/ or attack subfolder (e.g., ./pix2pix_data/train/fgsm)")
parser.add_argument("--save_dir", type=str, default="./checkpoints", help="Directory to save checkpoints")
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--batch_size", type=int, default=4)
parser.add_argument("--lr", type=float, default=0.0002)
parser.add_argument("--lambda_l1", type=float, default=100.0)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = args.data_dir
SAVE_DIR = args.save_dir
os.makedirs(SAVE_DIR, exist_ok=True)

EPOCHS = args.epochs
BATCH_SIZE = args.batch_size
LR = args.lr
LAMBDA_L1 = args.lambda_l1
print(f"Training config -> data_dir={DATA_DIR}, save_dir={SAVE_DIR}, epochs={EPOCHS}, batch_size={BATCH_SIZE}, lr={LR}, lambda_l1={LAMBDA_L1}")

# ====================================
# 2️⃣ DATASET (Paired Images)
# ====================================
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

# We assume dataset structure:
# pix2pix_data/train/adv  → input (attacked)
# pix2pix_data/train/clean → target (clean)
class PairedDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, transform=None):
        self.adv_dir = os.path.join(root_dir, "adv")
        self.clean_dir = os.path.join(root_dir, "clean")
        self.adv_images = sorted(os.listdir(self.adv_dir))
        self.clean_images = sorted(os.listdir(self.clean_dir))
        self.transform = transform

    def __len__(self):
        return len(self.adv_images)

    def __getitem__(self, idx):
        from PIL import Image
        adv = Image.open(os.path.join(self.adv_dir, self.adv_images[idx])).convert("RGB")
        clean = Image.open(os.path.join(self.clean_dir, self.clean_images[idx])).convert("RGB")
        if self.transform:
            adv = self.transform(adv)
            clean = self.transform(clean)
        return adv, clean

dataset = PairedDataset(DATA_DIR, transform)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# ====================================
# 3️⃣ MODELS
# ====================================
generator = UNetGenerator().to(device)
discriminator = PatchDiscriminator().to(device)

criterion_GAN = nn.BCELoss()
criterion_L1 = nn.L1Loss()

optimizer_G = optim.Adam(generator.parameters(), lr=LR, betas=(0.5, 0.999))
optimizer_D = optim.Adam(discriminator.parameters(), lr=LR, betas=(0.5, 0.999))

# ====================================
# 4️⃣ TRAINING LOOP
# ====================================
print(f"Training on {device} for {EPOCHS} epochs...")

for epoch in range(EPOCHS):
    loop = tqdm(dataloader, leave=True)
    for i, (adv, clean) in enumerate(loop):
        adv = adv.to(device)
        clean = clean.to(device)
        real_label = torch.ones((adv.size(0), 1, 30, 30), device=device)
        fake_label = torch.zeros((adv.size(0), 1, 30, 30), device=device)

        # -----------------------------
        # Train Generator
        # -----------------------------
        optimizer_G.zero_grad()
        fake_clean = generator(adv)
        pred_fake = discriminator(adv, fake_clean)
        loss_G_GAN = criterion_GAN(pred_fake, real_label)
        loss_G_L1 = criterion_L1(fake_clean, clean) * LAMBDA_L1
        loss_G = loss_G_GAN + loss_G_L1
        loss_G.backward()
        optimizer_G.step()

        # -----------------------------
        # Train Discriminator
        # -----------------------------
        optimizer_D.zero_grad()
        pred_real = discriminator(adv, clean)
        loss_D_real = criterion_GAN(pred_real, real_label)
        pred_fake = discriminator(adv, fake_clean.detach())
        loss_D_fake = criterion_GAN(pred_fake, fake_label)
        loss_D = 0.5 * (loss_D_real + loss_D_fake)
        loss_D.backward()
        optimizer_D.step()

        loop.set_description(f"Epoch [{epoch+1}/{EPOCHS}]")
        loop.set_postfix(loss_G=loss_G.item(), loss_D=loss_D.item())

    # Save sample output after each epoch
    if (epoch + 1) % 5 == 0:
        utils.save_image(fake_clean[:4], f"{SAVE_DIR}/epoch_{epoch+1}_fake.png", normalize=True)
        utils.save_image(clean[:4], f"{SAVE_DIR}/epoch_{epoch+1}_real.png", normalize=True)
        torch.save(generator.state_dict(), f"{SAVE_DIR}/generator_{epoch+1}.pth")
        torch.save(discriminator.state_dict(), f"{SAVE_DIR}/discriminator_{epoch+1}.pth")

print("✅ Training complete! Models saved in 'checkpoints/' folder.")
