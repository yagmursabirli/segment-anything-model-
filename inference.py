import cv2
import torch
import numpy as np

from segment_anything import sam_model_registry, SamPredictor

# 1) CİHAZ SEÇİMİ
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Kullanılan cihaz:", DEVICE)

# 2) MODEL AYARLARI
CHECKPOINT_PATH = "checkpoints/sam_vit_h_4b8939.pth"
MODEL_TYPE = "vit_h"

# 3) MODELİ YÜKLE
sam = sam_model_registry[MODEL_TYPE](checkpoint=CHECKPOINT_PATH)
sam.to(device=DEVICE)
predictor = SamPredictor(sam)

# 4) RESMİ YÜKLE
IMAGE_PATH = "images/test/input2.jpg"
image_bgr = cv2.imread(IMAGE_PATH)

if image_bgr is None:
    raise FileNotFoundError(f"Resim bulunamadı: {IMAGE_PATH}")

image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

# 5) RESMİ MODELE VER
predictor.set_image(image_rgb)

# 6) BURAYA ÇOKLU NOKTA-LABEL LİSTESİNİ YAPIŞTIR
# ÖRNEK:
# point_coords = [(1270,616),(1200,650),(1100,700),(1300,630)]
# point_labels = [1,1,1,1]

point_coords = np.array([
    (1018, 473), (1029, 713), (970, 579), (1659, 466), (1649, 682), (1681, 579), (1274, 446), (1294, 716), (1691, 934), (1529, 1088), (1623, 1010), (1632, 787), (1379, 993), (1223, 865)
])

point_labels = np.array([
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
])

# 7) MASKE ÜRETİMİ
masks, scores, logits = predictor.predict(
    point_coords=point_coords,
    point_labels=point_labels,
    multimask_output=False
)

mask = masks[0]

# 8) MASK İŞLEME
mask_uint8 = mask.astype(np.uint8)

fg = image_bgr * mask_uint8[:, :, None]

bg = np.ones_like(image_bgr) * 255

inv_mask = 1 - mask_uint8
bg_part = bg * inv_mask[:, :, None]

result = fg + bg_part

# 9) KAYDET VE GÖSTER
OUTPUT_PATH = "images/test/output.png"
cv2.imwrite(OUTPUT_PATH, result)
print("Kaydedildi:", OUTPUT_PATH)

cv2.imshow("result", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
