# Adversarial Attack Detection and Defense for Image Classification

## Overview
This project demonstrates adversarial attacks on image classification models and implements defense mechanisms to improve robustness.

## Features
- FGSM Attack
- PGD Attack
- BIM Attack
- ResNet-18 Image Classification
- Pix2Pix UNet Defense Model
- Streamlit Web Interface
- Real-Time Image Testing

## Technologies Used
- Python
- PyTorch
- Streamlit
- NumPy
- OpenCV
- PIL

## Project Workflow
1. Upload Image
2. Classify Using ResNet-18
3. Generate Adversarial Example
4. Apply Pix2Pix UNet Defense
5. Compare Results

## Results
The defense model successfully restores image quality and improves classification accuracy against adversarial attacks.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
