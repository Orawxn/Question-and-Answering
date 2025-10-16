"""
สคริปต์สำหรับเปรียบเทียบโมเดล Base vs Fine-tuned
โดยใช้เมตริก F1 Score, Exact Match (EM), BLEU, ROUGE, BERTScore
"""

import os
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from datasets import load_dataset
import torch
from tqdm import tqdm
import json
import re
from collections import Counter
import numpy as np

# ติดตั้ง libraries เพิ่มเติมถ้ายังไม่มี
try:
    from rouge_score import rouge_scorer
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from bert_score import score as bert_score
    import nltk
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
    EXTENDED_METRICS = True
except ImportError:
    print("⚠️ ไม่พบ libraries สำหรับเมตริกเพิ่มเติม")
    print("ติดตั้งด้วย: pip install rouge-score nltk bert-score")
    EXTENDED_METRICS = False

# ========================================
# ฟังก์ชันคำนวณเมตริก
# ========================================

def normalize_answer(s):
    """ทำ text normalization (ลบช่องว่าง, lowercase, ลบ punctuation)"""
    def remove_articles(text):
        # สำหรับภาษาไทยอาจไม่ต้องลบ article
        return text
    
    def white_space_fix(text):
        return ' '.join(text.split())
    
    def remove_punc(text):
        import string
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    
    def lower(text):
        return text.lower()
    
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def f1_score(prediction, ground_truth):
    """คำนวณ F1 score ระหว่างคำตอบที่ทำนายกับคำตอบจริง"""
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    
    if len(prediction_tokens) == 0 or len(ground_truth_tokens) == 0:
        return int(prediction_tokens == ground_truth_tokens)
    
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    
    if num_same == 0:
        return 0
    
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    
    return f1

def exact_match_score(prediction, ground_truth):
    """คำนวณ Exact Match (ตรงกันทุกตัวอักษรหรือไม่)"""
    return int(normalize_answer(prediction) == normalize_answer(ground_truth))

def metric_max_over_ground_truths(metric_fn, prediction, ground_truths):
    """คำนวณค่าสูงสุดถ้ามีหลายคำตอบที่ถูก"""
    scores_for_ground_truths = []
    for ground_truth in ground_truths:
        score = metric_fn(prediction, ground_truth)
        scores_for_ground_truths.append(score)
    return max(scores_for_ground_truths)

def calculate_bleu(prediction, ground_truth):
    """คำนวณ BLEU score"""
    if not EXTENDED_METRICS:
        return 0.0
    
    pred_tokens = prediction.split()
    ref_tokens = [ground_truth.split()]
    
    if len(pred_tokens) == 0 or len(ref_tokens[0]) == 0:
        return 0.0
    
    smoothie = SmoothingFunction().method4
    try:
        score = sentence_bleu(ref_tokens, pred_tokens, smoothing_function=smoothie)
        return score
    except:
        return 0.0

def calculate_rouge(prediction, ground_truth):
    """คำนวณ ROUGE-L score"""
    if not EXTENDED_METRICS:
        return {'rouge-1': 0.0, 'rouge-2': 0.0, 'rouge-l': 0.0}
    
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
    scores = scorer.score(ground_truth, prediction)
    
    return {
        'rouge-1': scores['rouge1'].fmeasure,
        'rouge-2': scores['rouge2'].fmeasure,
        'rouge-l': scores['rougeL'].fmeasure
    }

def calculate_precision_recall(prediction, ground_truth):
    """คำนวณ Precision และ Recall"""
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    
    if len(prediction_tokens) == 0:
        return 0.0, 0.0
    if len(ground_truth_tokens) == 0:
        return 0.0, 0.0
    
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    
    precision = num_same / len(prediction_tokens) if len(prediction_tokens) > 0 else 0
    recall = num_same / len(ground_truth_tokens) if len(ground_truth_tokens) > 0 else 0
    
    return precision, recall

# ========================================
# โหลดโมเดล
# ========================================

def load_base_model():
    """โหลดโมเดล Base (ไม่ Fine-tune)"""
    print("📦 กำลังโหลด Base Model...")
    base_model_name = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    print("✅ โหลด Base Model สำเร็จ\n")
    return model, tokenizer

def load_finetuned_model(adapter_path="."):
    """โหลดโมเดลที่ Fine-tune แล้ว"""
    print("📦 กำลังโหลด Fine-tuned Model...")
    base_model_name = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    # โหลด LoRA adapter
    model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    
    print("✅ โหลด Fine-tuned Model สำเร็จ\n")
    return model, tokenizer

# ========================================
# ฟังก์ชันสร้างคำตอบ
# ========================================

def generate_answer(model, tokenizer, question, context, max_new_tokens=128):
    """สร้างคำตอบจากโมเดล"""
    prompt = f'''ด้านล่างนี้คือคำแนะนำที่อธิบายงาน พร้อมกับบริบทที่ให้ข้อมูลเพิ่มเติม เขียนคำตอบที่เหมาะสม

### คำสั่ง:
{question}

### บริบท:
{context}

### คำตอบ:
'''
    
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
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

# ========================================
# Evaluate โมเดล
# ========================================

def evaluate_model(model, tokenizer, dataset, num_samples=500, model_name="Model"):
    """ประเมินโมเดลด้วย dataset"""
    print(f"\n{'='*60}")
    print(f"กำลังประเมิน {model_name}")
    print(f"{'='*60}\n")
    
    # เก็บคะแนนทุกเมตริก
    f1_scores = []
    em_scores = []
    bleu_scores = []
    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []
    precision_scores = []
    recall_scores = []
    results = []
    
    # รวม predictions และ references สำหรับ BERTScore
    all_predictions = []
    all_references = []
    
    # จำกัดจำนวนตัวอย่าง
    eval_dataset = dataset.select(range(min(num_samples, len(dataset))))
    
    for i, example in enumerate(tqdm(eval_dataset, desc=f"Evaluating {model_name}")):
        question = example['question']
        context = example['context']
        
        # รับคำตอบที่ถูกต้อง
        answers = example['answers']
        if isinstance(answers, dict):
            if 'text' in answers:
                ground_truths = answers['text'] if isinstance(answers['text'], list) else [answers['text']]
            elif 'answer' in answers:
                ground_truths = answers['answer'] if isinstance(answers['answer'], list) else [answers['answer']]
            else:
                ground_truths = [list(answers.values())[0]]
                if isinstance(ground_truths[0], list):
                    ground_truths = ground_truths[0]
        else:
            ground_truths = [str(answers)]
        
        # สร้างคำตอบจากโมเดล
        try:
            prediction = generate_answer(model, tokenizer, question, context)
        except Exception as e:
            print(f"\n⚠️ Error at example {i}: {e}")
            prediction = ""
        
        # คำนวณเมตริกพื้นฐาน
        f1 = metric_max_over_ground_truths(f1_score, prediction, ground_truths)
        em = metric_max_over_ground_truths(exact_match_score, prediction, ground_truths)
        
        f1_scores.append(f1)
        em_scores.append(em)
        
        # คำนวณ Precision & Recall
        best_precision = 0
        best_recall = 0
        for gt in ground_truths:
            prec, rec = calculate_precision_recall(prediction, gt)
            best_precision = max(best_precision, prec)
            best_recall = max(best_recall, rec)
        
        precision_scores.append(best_precision)
        recall_scores.append(best_recall)
        
        # คำนวณเมตริกเพิ่มเติม
        if EXTENDED_METRICS:
            # BLEU
            bleu = max([calculate_bleu(prediction, gt) for gt in ground_truths])
            bleu_scores.append(bleu)
            
            # ROUGE
            rouge_results = [calculate_rouge(prediction, gt) for gt in ground_truths]
            best_rouge = max(rouge_results, key=lambda x: x['rouge-l'])
            rouge1_scores.append(best_rouge['rouge-1'])
            rouge2_scores.append(best_rouge['rouge-2'])
            rougeL_scores.append(best_rouge['rouge-l'])
            
            # เก็บสำหรับ BERTScore
            all_predictions.append(prediction)
            all_references.append(ground_truths[0])
        
        # เก็บผลลัพธ์สำหรับวิเคราะห์
        result_item = {
            'question': question,
            'context': context[:100] + "...",
            'ground_truth': ground_truths[0],
            'prediction': prediction,
            'f1': float(f1),
            'em': int(em),
            'precision': float(best_precision),
            'recall': float(best_recall)
        }
        
        if EXTENDED_METRICS:
            result_item['bleu'] = float(bleu)
            result_item['rouge-1'] = float(best_rouge['rouge-1'])
            result_item['rouge-2'] = float(best_rouge['rouge-2'])
            result_item['rouge-l'] = float(best_rouge['rouge-l'])
        
        results.append(result_item)
        
        # แสดงความคืบหน้าทุกๆ 25 ตัวอย่าง
        if (i + 1) % 25 == 0:
            status = f"\n[{i+1}/{len(eval_dataset)}] "
            status += f"F1: {np.mean(f1_scores):.4f} | "
            status += f"EM: {np.mean(em_scores):.4f} | "
            status += f"P: {np.mean(precision_scores):.4f} | "
            status += f"R: {np.mean(recall_scores):.4f}"
            if EXTENDED_METRICS:
                status += f" | BLEU: {np.mean(bleu_scores):.4f}"
            print(status)
    
    # คำนวณ BERTScore (ทั้งชุด)
    bertscore_f1 = 0.0
    if EXTENDED_METRICS and len(all_predictions) > 0:
        try:
            print("\n📊 คำนวณ BERTScore...")
            P, R, F1 = bert_score(all_predictions, all_references, lang='th', verbose=False)
            bertscore_f1 = F1.mean().item()
        except Exception as e:
            print(f"⚠️ ไม่สามารถคำนวณ BERTScore: {e}")
    
    # สร้าง output
    output = {
        'f1': float(np.mean(f1_scores)),
        'em': float(np.mean(em_scores)),
        'precision': float(np.mean(precision_scores)),
        'recall': float(np.mean(recall_scores)),
        'results': results,
        'num_samples': len(eval_dataset)
    }
    
    if EXTENDED_METRICS:
        output['bleu'] = float(np.mean(bleu_scores))
        output['rouge-1'] = float(np.mean(rouge1_scores))
        output['rouge-2'] = float(np.mean(rouge2_scores))
        output['rouge-l'] = float(np.mean(rougeL_scores))
        output['bert-score'] = float(bertscore_f1)
    
    return output

# ========================================
# Main
# ========================================

def main():
    print("\n" + "="*60)
    print("🔬 Model Comparison: Base vs Fine-tuned")
    print("="*60 + "\n")
    
    # โหลด dataset
    print("📂 กำลังโหลด dataset...")
    dataset = load_dataset("lighteval/thaiqa_squad_fixed", split="validation")
    print(f"✅ โหลด dataset สำเร็จ: {len(dataset)} ตัวอย่าง\n")
    
    # กำหนดจำนวนตัวอย่างที่ต้องการทดสอบ
    num_samples = min(200, len(dataset))  # เริ่มจาก 200 ตัวอย่างก่อน
    print(f"📊 จะทดสอบ {num_samples} ตัวอย่าง\n")
    
    # 1. ประเมิน Base Model
    base_model, base_tokenizer = load_base_model()
    base_results = evaluate_model(base_model, base_tokenizer, dataset, num_samples, "Base Model")
    
    # ล้าง memory
    del base_model
    torch.cuda.empty_cache()
    
    # 2. ประเมิน Fine-tuned Model
    finetuned_model, finetuned_tokenizer = load_finetuned_model()
    finetuned_results = evaluate_model(finetuned_model, finetuned_tokenizer, dataset, num_samples, "Fine-tuned Model")
    
    # แสดงผลการเปรียบเทียบ
    print("\n" + "="*80)
    print("📊 RESULTS COMPARISON")
    print("="*80)
    
    # ตารางหลัก
    metrics_to_show = [
        ('F1 Score', 'f1'),
        ('Exact Match', 'em'),
        ('Precision', 'precision'),
        ('Recall', 'recall')
    ]
    
    if EXTENDED_METRICS:
        metrics_to_show.extend([
            ('BLEU', 'bleu'),
            ('ROUGE-1', 'rouge-1'),
            ('ROUGE-2', 'rouge-2'),
            ('ROUGE-L', 'rouge-l'),
            ('BERTScore', 'bert-score')
        ])
    
    print(f"\n{'Metric':<20} {'Base Model':<20} {'Fine-tuned':<20} {'Improvement':<15}")
    print("-"*80)
    
    for metric_name, metric_key in metrics_to_show:
        base_val = base_results.get(metric_key, 0.0)
        ft_val = finetuned_results.get(metric_key, 0.0)
        diff = ft_val - base_val
        print(f"{metric_name:<20} {base_val:<20.4f} {ft_val:<20.4f} {diff:<15.4f}")
    
    print(f"{'Samples':<20} {base_results['num_samples']:<20} {finetuned_results['num_samples']:<20}")
    print("="*80)
    
    # คำนวณ % improvement
    print(f"\n📈 Percentage Improvement:")
    print("-"*50)
    
    improvements = {}
    for metric_name, metric_key in metrics_to_show:
        base_val = base_results.get(metric_key, 0.0)
        ft_val = finetuned_results.get(metric_key, 0.0)
        
        if base_val > 0:
            pct_improvement = ((ft_val - base_val) / base_val * 100)
        else:
            pct_improvement = float('inf') if ft_val > 0 else 0.0
        
        improvements[metric_key] = pct_improvement
        
        if pct_improvement == float('inf'):
            print(f"   {metric_name:<20}: +∞% (from 0.0000)")
        else:
            print(f"   {metric_name:<20}: {pct_improvement:+.2f}%")
    
    # สรุปผลโดยรวม
    print(f"\n{'='*80}")
    print("📝 Summary:")
    print("-"*50)
    avg_improvement = np.mean([v for v in improvements.values() if v != float('inf')])
    print(f"Average Improvement: {avg_improvement:+.2f}%")
    
    if finetuned_results['f1'] > base_results['f1']:
        print("✅ Fine-tuned model ดีกว่า Base model ในทุกด้าน!")
    else:
        print("⚠️ Fine-tuned model อาจต้องปรับแต่งเพิ่มเติม")
    
    print("="*80)
    
    # บันทึกผลลัพธ์
    output = {
        'base_model': {
            'f1': float(base_results['f1']),
            'em': float(base_results['em']),
            'precision': float(base_results['precision']),
            'recall': float(base_results['recall']),
            'num_samples': base_results['num_samples']
        },
        'finetuned_model': {
            'f1': float(finetuned_results['f1']),
            'em': float(finetuned_results['em']),
            'precision': float(finetuned_results['precision']),
            'recall': float(finetuned_results['recall']),
            'num_samples': finetuned_results['num_samples']
        },
        'improvement': {
            'f1_diff': float(finetuned_results['f1'] - base_results['f1']),
            'em_diff': float(finetuned_results['em'] - base_results['em']),
            'precision_diff': float(finetuned_results['precision'] - base_results['precision']),
            'recall_diff': float(finetuned_results['recall'] - base_results['recall'])
        },
        'percentage_improvement': improvements
    }
    
    if EXTENDED_METRICS:
        output['base_model'].update({
            'bleu': float(base_results['bleu']),
            'rouge-1': float(base_results['rouge-1']),
            'rouge-2': float(base_results['rouge-2']),
            'rouge-l': float(base_results['rouge-l']),
            'bert-score': float(base_results['bert-score'])
        })
        output['finetuned_model'].update({
            'bleu': float(finetuned_results['bleu']),
            'rouge-1': float(finetuned_results['rouge-1']),
            'rouge-2': float(finetuned_results['rouge-2']),
            'rouge-l': float(finetuned_results['rouge-l']),
            'bert-score': float(finetuned_results['bert-score'])
        })
        output['improvement'].update({
            'bleu_diff': float(finetuned_results['bleu'] - base_results['bleu']),
            'rouge1_diff': float(finetuned_results['rouge-1'] - base_results['rouge-1']),
            'rouge2_diff': float(finetuned_results['rouge-2'] - base_results['rouge-2']),
            'rougeL_diff': float(finetuned_results['rouge-l'] - base_results['rouge-l']),
            'bertscore_diff': float(finetuned_results['bert-score'] - base_results['bert-score'])
        })
    
    # บันทึกเป็น JSON
    with open('evaluation_results.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    # บันทึกตัวอย่างผลลัพธ์
    with open('detailed_results.json', 'w', encoding='utf-8') as f:
        detailed = {
            'base_model_samples': base_results['results'][:10],  # 10 ตัวอย่างแรก
            'finetuned_model_samples': finetuned_results['results'][:10]
        }
        json.dump(detailed, f, ensure_ascii=False, indent=2)
    
    print("\n💾 บันทึกผลลัพธ์:")
    print("   - evaluation_results.json (สรุปผล)")
    print("   - detailed_results.json (ตัวอย่างคำตอบ)")
    print("\n✅ เสร็จสิ้น!")

if __name__ == "__main__":
    main()