import cv2
import numpy as np
import torch
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
from PIL import Image
import clip

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CHECKPOINT_PATH = "checkpoints/sam_vit_h_4b8939.pth"

sam = sam_model_registry["vit_h"](checkpoint=CHECKPOINT_PATH).to(DEVICE)
mask_generator = SamAutomaticMaskGenerator(sam)

model, preprocess = clip.load("ViT-B/32", device=DEVICE)
prototype = np.load("prototype.npy")

IMAGE_PATH = "images/test/input_new.jpg"
img_bgr = cv2.imread(IMAGE_PATH)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

masks = mask_generator.generate(img_rgb)

best_sim = -999
best_mask = None

for m in masks:
    seg = m["segmentation"].astype(np.uint8)
    masked = img_rgb * seg[:,:,None]
    pil = Image.fromarray(masked)
    inp = preprocess(pil).unsqueeze(0).to(DEVICE)
    feat = model.encode_image(inp).detach().cpu().numpy()[0]
    sim = np.dot(feat, prototype) / (np.linalg.norm(feat)*np.linalg.norm(prototype))

    if sim > best_sim:
        best_sim = sim
        best_mask = seg

# Beyaz arka plan
mask_uint8 = best_mask
fg = img_bgr * mask_uint8[:,:,None]
bg = np.ones_like(img_bgr)*255
inv = 1 - mask_uint8
result = fg + bg*inv[:,:,None]

cv2.imwrite("auto_output.png", result)
print("Kaydedildi: auto_output.png")
