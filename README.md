# 🧠 Segment Anything + CLIP Prototype Learning  
### **Automatic Object Segmentation Without Clicking (Few-shot Training)**

Bu proje; Segment Anything Model (SAM) ile elle işaretlenen birkaç örnek fotoğraf kullanarak, CLIP tabanlı prototip öğrenme sistemi oluşturur.  
Daha sonra yeni bir fotoğrafta **hiç tıklama yapmadan** otomatik segmentasyon yapar ve arka planı beyaza çevirir.

---

# 🚀 1. Repoyu Klonla

```bash
git clone https://github.com/yagmursabirli/segment-anything-model-.git
cd segment-anything-model-


🐍 2. Sanal Ortam Oluştur & Aktifleştir
Windows:
python -m venv .venv
.venv\Scripts\activate



📦 3. Gerekli Paketleri Kur
pip install -r requirements.txt



📥 4. SAM Checkpoint İndir (Model Dosyası)

SAM ViT-L (önerilen) modeli indir:

👉 https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth

Sonra şu klasöre koy:

checkpoints/sam_vit_l_0b3195.pth


🖼️ 5. Eğitim (Training) Fotoğraflarını Ekleyin

Aşağıya konsepti öğreteceğiniz fotoğrafları yerleştirin:

images/train/
   input1.jpg
   input2.jpg
   ...

🎯 6. Eğitim Fotoğraflarını Noktalarla Etiketle (Mask Kaydet)

Komut:

python save_masks.py

🧠 7. Prototip Vektörünü Oluştur (Öğrenme)
python build_prototype.py

🤖 8. Yeni Fotoğrafta Otomatik Segmentasyon

Yeni fotoğrafı ekleyin:

images/test/input_new.jpg


Komut:

python auto_inference.py


Sonuç otomatik olarak kaydedilir:

auto_output.png


Bu çıktı:

Nesneyi otomatik bulur

Arka planı beyaz yapar

Hiç tıklama gerektirmez
