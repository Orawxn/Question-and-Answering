<<<<<<< HEAD
# Question-and-Answering
=======
# 🧠 Qwen2.5-ThaiQA (LoRA, Windows Version)

ระบบถาม-ตอบภาษาไทยด้วยโมเดล **Qwen2.5-3B-Instruct (4-bit)** พร้อม **LoRA adapter** ที่เทรนกับชุดข้อมูล ThaiQA  
สามารถรันได้ในเครื่อง Windows ที่มี Python และ CUDA 11.8

---

## วิธีรัน
เปิด Terminal ใน VS Code
python run_qa.py

สามารถดูตัวอย่างบริบท-คำถาม-คำตอบจากชุด ThaiQA ได้ที่
https://huggingface.co/datasets/lighteval/thaiqa_squad_fixed/viewer/default/validation


---

## ⚙️ สิ่งที่ต้องมีก่อนเริ่ม

- **Python 3.10 – 3.11**
- **CUDA 11.8** (ถ้ามี GPU)
- อินเทอร์เน็ต (สำหรับดาวน์โหลด base model ครั้งแรก)

---

## 🚀 ขั้นตอนการใช้งาน (Windows)

### 1️⃣ สร้างและเปิดใช้งาน Virtual Environment
เปิดโฟลเดอร์โปรเจกต์นี้ใน **VS Code**  
จากนั้นเปิด Terminal แล้วพิมพ์

python -m venv venv
.\venv\Scripts\activate

จะเห็นชื่อ (qwen_env) ด้านหน้าบรรทัดใน Terminal แปลว่าเปิดใช้งานสำเร็จแล้ว

2️⃣ ติดตั้ง PyTorch ให้ตรงกับ CUDA 11.8

### ถ้ามีการ์ดจอ NVIDIA (CUDA 11.8):
pip install torch==2.3.1+cu118 torchvision==0.18.1+cu118 torchaudio==2.3.1+cu118 --index-url https://download.pytorch.org/whl/cu118

### ถ้าไม่มี GPU หรือใช้ CPU เท่านั้น:
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1

### 3️⃣ ติดตั้งแพ็กเกจอื่น ๆ
pip install -r requirements.txt

***ถ้า bitsandbytes ติดตั้งไม่ผ่าน (บางเครื่อง Windows):***

pip install bitsandbytes-windows

>>>>>>> 484fbf1 (add qwen2.5 thaiqa)
