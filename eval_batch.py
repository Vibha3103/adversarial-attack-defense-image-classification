import argparse
import os
import csv
from typing import List, Tuple, Optional

import torch
from torchvision import transforms
from PIL import Image

from core import DEVICE, run_attack, predict_label, psnr, ssim
from models.generator import UNetGenerator


def load_image_to_tensor(path: str, size: int = 256) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    tfs = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ])
    x = tfs(img).unsqueeze(0).to(DEVICE)
    return x


def list_images(folder: str) -> List[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    out = []
    for root, _, files in os.walk(folder):
        for f in files:
            if os.path.splitext(f.lower())[1] in exts:
                out.append(os.path.join(root, f))
    out.sort()
    return out


def load_generator_checkpoint(ckpt_path: str) -> Tuple[Optional[torch.nn.Module], Optional[str]]:
    try:
        G = UNetGenerator().to(DEVICE)
        try:
            state = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
            if isinstance(state, dict):
                sd = state.get("state_dict", state)
                G.load_state_dict(sd)
            elif isinstance(state, torch.nn.Module):
                G.load_state_dict(state.state_dict())
            else:
                G.load_state_dict(state)
            G.eval()
            return G, None
        except Exception as e1:
            try:
                from torch.serialization import add_safe_globals  # type: ignore
                add_safe_globals([UNetGenerator])
            except Exception:
                pass
            try:
                state = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
                if isinstance(state, torch.nn.Module):
                    G.load_state_dict(state.state_dict())
                elif isinstance(state, dict):
                    sd = state.get("state_dict", state)
                    G.load_state_dict(sd)
                else:
                    G.load_state_dict(state)
                G.eval()
                return G, None
            except Exception as e2:
                return None, f"Safe load failed: {e1}; fallback failed: {e2}"
    except Exception as e:
        return None, str(e)


def evaluate_folder(images_dir: str,
                    attack_name: str,
                    eps: float,
                    alpha: float,
                    steps: int,
                    checkpoint: Optional[str],
                    out_csv: str,
                    out_summary_csv: str,
                    out_latex: str) -> None:
    files = list_images(images_dir)
    if not files:
        raise SystemExit(f"No images found in: {images_dir}")

    G = None
    if checkpoint:
        G, err = load_generator_checkpoint(checkpoint)
        if err:
            print(f"[WARN] Failed to load checkpoint '{checkpoint}': {err}")
            G = None
        if G is not None:
            G.eval()

    rows = []
    clean_matches = 0
    adv_matches = 0
    def_matches = 0
    conf_clean_sum = 0.0
    conf_adv_sum = 0.0
    conf_def_sum = 0.0
    psnr_vals: List[float] = []
    ssim_vals: List[float] = []

    for p in files:
        try:
            x = load_image_to_tensor(p, 256)
        except Exception as e:
            print(f"[SKIP] Failed to load {p}: {e}")
            continue

        name0, conf0 = predict_label(x)
        conf_clean_sum += float(conf0)
        clean_label = name0
        clean_matches += 1  # Clean equals itself by definition

        try:
            x_adv = run_attack(x, attack_name, eps=eps, alpha=alpha, steps=steps)
        except Exception as e:
            print(f"[WARN] Attack failed on {p}: {e}; using original as adversarial")
            x_adv = x.clone()

        name_adv, conf_adv = predict_label(x_adv)
        conf_adv_sum += float(conf_adv)
        if name_adv == clean_label:
            adv_matches += 1

        name_def, conf_def = "", 0.0
        v_psnr, v_ssim = None, None
        x_def = None
        if G is not None:
            with torch.no_grad():
                out = G(x_adv)
            x_def = (out + 1) / 2
            x_def = x_def.clamp(0, 1)
            name_def, conf_def = predict_label(x_def)
            conf_def_sum += float(conf_def)
            if name_def == clean_label:
                def_matches += 1
            try:
                v_psnr = psnr(x, x_def)
                v_ssim = ssim(x, x_def)
                psnr_vals.append(float(v_psnr))
                ssim_vals.append(float(v_ssim))
            except Exception:
                pass

        rows.append({
            "file": os.path.relpath(p, images_dir),
            "clean_label": clean_label,
            "clean_conf": float(conf0),
            "adv_label": name_adv,
            "adv_conf": float(conf_adv),
            "def_label": name_def,
            "def_conf": float(conf_def),
            "psnr": "" if v_psnr is None else float(v_psnr),
            "ssim": "" if v_ssim is None else float(v_ssim),
        })

    n = len(rows)
    if n == 0:
        raise SystemExit("No valid images processed.")

    top1_clean = clean_matches / n  # always 1.0 under pseudo-GT
    top1_adv = adv_matches / n
    top1_def = def_matches / n if (G is not None) else None

    mean_conf_clean = conf_clean_sum / n
    mean_conf_adv = conf_adv_sum / n
    mean_conf_def = (conf_def_sum / n) if (G is not None) else None

    mean_psnr = (sum(psnr_vals) / len(psnr_vals)) if psnr_vals else None
    mean_ssim = (sum(ssim_vals) / len(ssim_vals)) if ssim_vals else None

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(out_summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Condition", "Top1_Accuracy", "Mean_Confidence", "PSNR", "SSIM"])
        w.writerow(["Clean", f"{top1_clean:.4f}", f"{mean_conf_clean:.4f}", "N/A", "N/A"])  
        w.writerow(["Adversarial", f"{top1_adv:.4f}", f"{mean_conf_adv:.4f}", "N/A", "N/A"])  
        if G is not None:
            w.writerow(["Defended",
                        f"{top1_def:.4f}" if top1_def is not None else "",
                        f"{mean_conf_def:.4f}" if mean_conf_def is not None else "",
                        f"{mean_psnr:.4f}" if mean_psnr is not None else "",
                        f"{mean_ssim:.4f}" if mean_ssim is not None else ""]) 

    with open(out_latex, "w", encoding="utf-8") as f:
        f.write("\\begin{table}[H]\n")
        f.write("\\centering\n")
        f.write("\\caption{Comparative Analysis of Classifier Performance (Batch)}\n")
        f.write("\\begin{tabularx}{\\textwidth}{|c|X|X|X|X|}\\hline\n")
        f.write("\\textbf{Condition} & \\textbf{Top-1 Accuracy} & \\textbf{Mean Confidence} & \\textbf{PSNR (dB)} & \\textbf{SSIM} \\\\ \\hline\n")
        f.write(f"Clean & {top1_clean:.4f} & {mean_conf_clean:.4f} & N/A & N/A \\\\ \\hline\n")
        f.write(f"Adversarial & {top1_adv:.4f} & {mean_conf_adv:.4f} & N/A & N/A \\\\ \\hline\n")
        if G is not None:
            ps = (f"{mean_psnr:.4f}" if mean_psnr is not None else "")
            ss = (f"{mean_ssim:.4f}" if mean_ssim is not None else "")
            f.write(f"Defended & {top1_def:.4f} & {mean_conf_def:.4f} & {ps} & {ss} \\\\ \\hline\n")
        f.write("\\end{tabularx}\n\\end{table}\n")

    print("Saved per-image:", out_csv)
    print("Saved summary:", out_summary_csv)
    print("Saved LaTeX table:", out_latex)


def main():
    p = argparse.ArgumentParser(description="Batch evaluation for adversarial attacks and pix2pix defense")
    p.add_argument("--images", required=True, help="Folder path with images")
    p.add_argument("--attack", default="FGSM", choices=["FGSM", "PGD", "BIM"], help="Attack type")
    p.add_argument("--eps", type=float, default=8/255, help="Attack epsilon [0,1]")
    p.add_argument("--alpha", type=float, default=2/255, help="Attack step size")
    p.add_argument("--steps", type=int, default=10, help="Attack steps (>=1)")
    p.add_argument("--checkpoint", default="", help="Path to pix2pix generator checkpoint (.pth)")
    p.add_argument("--out_prefix", default="batch_eval", help="Output file prefix (CSV, summary CSV, LaTeX)")
    args = p.parse_args()

    checkpoint = args.checkpoint if args.checkpoint else None
    out_csv = f"{args.out_prefix}_per_image.csv"
    out_summary_csv = f"{args.out_prefix}_summary.csv"
    out_latex = f"{args.out_prefix}_table.tex"

    evaluate_folder(images_dir=args.images,
                    attack_name=args.attack,
                    eps=args.eps,
                    alpha=args.alpha,
                    steps=args.steps,
                    checkpoint=checkpoint,
                    out_csv=out_csv,
                    out_summary_csv=out_summary_csv,
                    out_latex=out_latex)


if __name__ == "__main__":
    main()
