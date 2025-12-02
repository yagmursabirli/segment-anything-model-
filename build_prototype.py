import numpy as np
import torch
import clip
from PIL import Image
import cv2
import os

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model, preprocess = clip.load("ViT-B/32", device=DEVICE)

mask_dir = "masks"
train_dir = "images/train"

embeddings = []

for mask_file in os.listdir(mask_dir):
    if not mask_file.endswith(".npy"): continue

    mask_path = os.path.join(mask_dir, mask_file)
    mask = np.load(mask_path)

    img_name = mask_file.replace(".npy",".jpg")
    img_path = os.path.join(train_dir, img_name)
    bgr = cv2.imread(img_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    masked = rgb * mask[:,:,None]

    pil = Image.fromarray(masked)
    inp = preprocess(pil).unsqueeze(0).to(DEVICE)
    feat = model.encode_image(inp).detach().cpu().numpy()
    embeddings.append(feat)

embeddings = np.vstack(embeddings)
prototype = embeddings.mean(axis=0)
np.save("prototype.npy", prototype)

print("Prototype kaydedildi: prototype.npy")
