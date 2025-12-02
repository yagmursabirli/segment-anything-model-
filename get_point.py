import cv2

IMAGE_PATH = "images/test/input2.jpg"

image = cv2.imread(IMAGE_PATH)
if image is None:
    raise FileNotFoundError(IMAGE_PATH)

points = []  # (x, y)
labels = []  # 1: foreground, 0: background

print("Sol tık = POZİTİF (1)")
print("Sağ tık = NEGATİF (0)")
print("ESC = bitir")

def callback(event, x, y, flags, param):
    global points, labels

    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        labels.append(1)
        print(f"Pozitif nokta eklendi: ({x}, {y})")

    elif event == cv2.EVENT_RBUTTONDOWN:
        points.append((x, y))
        labels.append(0)
        print(f"Negatif nokta eklendi: ({x}, {y})")

cv2.namedWindow("image", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("image", callback)

while True:
    temp = image.copy()
    for (x, y), l in zip(points, labels):
        color = (0,255,0) if l == 1 else (0,0,255)  # yeşil=pozitif, kırmızı=negatif
        cv2.circle(temp, (x,y), 5, color, -1)

    cv2.imshow("image", temp)
    key = cv2.waitKey(1) & 0xFF

    if key == 27:  # ESC
        break

cv2.destroyAllWindows()

print("\n--- SONUÇ ---")
print("point_coords =", points)
print("point_labels =", labels)
