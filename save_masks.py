import cv2
import numpy as np
import torch
from segment_anything import sam_model_registry, SamPredictor
import os

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CHECKPOINT_PATH = "checkpoints/sam_vit_h_4b8939.pth"
MODEL_TYPE = "vit_h"

train_dir = "images/train"   # BURAYA 10 foto koy
mask_dir = "masks"
os.makedirs(mask_dir, exist_ok=True)

sam = sam_model_registry[MODEL_TYPE](checkpoint=CHECKPOINT_PATH)
sam.to(DEVICE)
predictor = SamPredictor(sam)

# get_points.py bu dosyada aynıdır ama fonksiyon olarak çağıracağız
def pick_points(img):
    points = []
    labels = []

    def callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x,y)); labels.append(1)
            print("Pozitif:", x, y)
        if event == cv2.EVENT_RBUTTONDOWN:
            points.append((x,y)); labels.append(0)
            print("Negatif:", x, y)

    temp = img.copy()
    cv2.namedWindow("image", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("image", callback)

    while True:
        show = temp.copy()
        for (x,y), l in zip(points,labels):
            color = (0,255,0) if l==1 else (0,0,255)
            cv2.circle(show, (x,y), 4, color, -1)
        cv2.imshow("image", show)
        if cv2.waitKey(1) & 0xFF == 27: # ESC
            break

    cv2.destroyAllWindows()
    return np.array(points), np.array(labels)

for img_name in os.listdir(train_dir):
    if not img_name.lower().endswith((".jpg",".png",".jpeg")):
        continue
    
    path = os.path.join(train_dir, img_name)
    img = cv2.imread(path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    predictor.set_image(img_rgb)

    print(f"\n--- {img_name} için işaretleme yap ---")
    pts, lbls = pick_points(img)

    masks, _, _ = predictor.predict(
        point_coords=pts,
        point_labels=lbls,
        multimask_output=False
    )

    mask = masks[0]
    mask_path = os.path.join(mask_dir, img_name.replace(".jpg",".npy"))
    np.save(mask_path, mask)
    print("Kaydedildi:", mask_path)
