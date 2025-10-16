import os
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

print("กำลังโหลดโมเดล...")

# ชื่อ base model และ path ของ LoRA adapter
base_model_name = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
lora_adapter_path = "./adapter" 

try:
    # โหลด tokenizer จาก base model
    print("กำลังโหลด tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_name,
        trust_remote_code=True
    )
    
    # โหลด base model
    print("กำลังโหลด base model (อาจใช้เวลาสักครู่...)...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    # โหลด LoRA adapter จากโฟลเดอร์ local
    print("กำลังโหลด LoRA adapter...")
    model = PeftModel.from_pretrained(
        model, 
        lora_adapter_path,
        is_trainable=False
    )
    
    print("✅ โหลดโมเดลสำเร็จ!\n")
    
except Exception as e:
    print(f"❌ Error: {e}")
    print("\nตรวจสอบ:")
    print("1. มี adapter_config.json และ adapter_model.safetensors ในโฟลเดอร์")
    print("2. มีการเชื่อมต่ออินเทอร์เน็ต (สำหรับดาวน์โหลด base model ครั้งแรก)")
    print("3. ติดตั้ง peft library แล้ว: pip install peft")
    exit(1)

def ask_question(question, context):
    prompt = f'''ด้านล่างนี้คือคำแนะนำที่อธิบายงาน พร้อมกับบริบทที่ให้ข้อมูลเพิ่มเติม เขียนคำตอบที่เหมาะสม

### คำสั่ง:
{question}

### บริบท:
{context}

### คำตอบ:
'''
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # ดึงเฉพาะส่วนคำตอบ
    if "### คำตอบ:" in result:
        answer = result.split("### คำตอบ:")[-1].strip()
    else:
        answer = result
    
    return answer

if __name__ == "__main__":
    print("="*60)
    print("Thai QA System - พิมพ์ 'exit' เพื่อออก")
    print("="*60)
    
    # ทดสอบโมเดล
    print("\n🧪 ทดสอบโมเดล...")
    try:
        test_answer = ask_question(
            "กรุงเทพฯ อยู่ที่ไหน",
            "กรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย ตั้งอยู่ในภาคกลาง"
        )
        print(f"คำตอบทดสอบ: {test_answer}\n")
    except Exception as e:
        print(f"⚠️ ทดสอบไม่สำเร็จ: {e}\n")
    
    # เริ่มใช้งาน
    while True:
        print("\n")
        context = input("📝 บริบท (หรือ 'exit' เพื่อออก): ")
        if context.lower() == 'exit':
            print("👋 ขอบคุณที่ใช้งาน!")
            break
            
        question = input("❓ คำถาม: ")
        if question.lower() == 'exit':
            print("👋 ขอบคุณที่ใช้งาน!")
            break
        
        if not context.strip() or not question.strip():
            print("⚠️ กรุณาใส่ทั้งบริบทและคำถาม")
            continue
        
        print("\n💭 กำลังคิด...")
        try:
            answer = ask_question(question, context)
            print(f"\n✅ คำตอบ: {answer}\n")
        except Exception as e:
            print(f"❌ เกิดข้อผิดพลาด: {e}")
        
        print("-"*60)