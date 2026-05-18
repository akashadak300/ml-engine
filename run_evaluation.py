import os
import requests
from datasets import load_dataset
import evaluate
from transformers import pipeline

def main():
    print("Loading evaluation metrics (BLEU & ROUGE)...")
    try:
        bleu = evaluate.load("sacrebleu")
        rouge = evaluate.load("rouge")
    except Exception as e:
        print(f"Failed to load metrics. Run 'pip install evaluate rouge_score sacrebleu'. Error: {e}")
        return

    print("Loading AI Detection Classifier (Hello-SimpleAI/chatgpt-detector-roberta)...")
    try:
        # Load the pipeline to detect ChatGPT text
        detector = pipeline("text-classification", model="Hello-SimpleAI/chatgpt-detector-roberta")
    except Exception as e:
        print(f"Failed to load AI Detector model: {e}")
        return

    print("Loading the 'ai-vs-human' dataset for evaluation...")
    try:
        # We take 20 samples for a fast evaluation proof-of-concept
        dataset = load_dataset("ilyasoulk/ai-vs-human", split="train[:20]") 
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return

    predictions = []
    references = []
    
    # Store the detection scores for calculating bypass rate
    original_ai_scores = []
    humanized_ai_scores = []

    print("\nStarting Evaluation Pipeline... (Ensure your Next.js AND Python servers are running!)")
    NEXTJS_API_URL = "http://localhost:3000/api/humanize"

    success_count = 0
    total_count = len(dataset)

    def get_ai_probability(text):
        # Truncate to first 500 characters to avoid model max length limits
        trunc_text = text[:500] 
        if not trunc_text.strip(): return 0.0
        
        try:
            results = detector(trunc_text)
            # The model outputs either 'Human' or 'ChatGPT'
            # We want the probability of 'ChatGPT'
            for res in results:
                if res['label'] == 'ChatGPT':
                    return res['score'] * 100
                elif res['label'] == 'Human':
                    return (1.0 - res['score']) * 100
        except:
            pass
        return 0.0

    for i, item in enumerate(dataset):
        ai_text = item.get('ai') or item.get('text') or item.get('ai_text') or item.get('generated_text')
        
        if not ai_text:
            continue
            
        print(f"\nProcessing sample {i+1}/{total_count}...")
        
        # 1. Establish the "Before" Benchmark
        orig_ai_score = get_ai_probability(ai_text)
        print(f"  -> Original AI Detection Score: {orig_ai_score:.1f}%")
        
        payload = {
            "text": ai_text,
            "tone": "neutral",
            "formality": "formal",
            "synonymIntensity": [1.0], 
            "transitionFreq": [0.2],
            "creativity": [0],
            "contextPreservation": [80],
            "preserveIntent": True,
            "verificationAlgorithm": "dice",
            "synonymEngine": "neural"
        }
        
        try:
            response = requests.post(NEXTJS_API_URL, json=payload, timeout=30)
            if response.status_code == 200:
                result = response.json()
                humanized = result.get('humanizedText', '')
                
                # 2. Establish the "After" Benchmark
                final_ai_score = get_ai_probability(humanized)
                print(f"  -> Humanized AI Detection Score: {final_ai_score:.1f}%")
                
                original_ai_scores.append(orig_ai_score)
                humanized_ai_scores.append(final_ai_score)
                
                predictions.append(humanized)
                references.append([ai_text]) 
                success_count += 1
            else:
                print(f"  -> Server returned error {response.status_code}. Is it running?")
        except Exception as e:
            print(f"  -> Request failed: {e}")
            print("Make sure your Next.js server is running on port 3000 and your Python server on port 8000.")
            break

    if success_count == 0:
        print("No samples were successfully processed. Exiting evaluation.")
        return

    print("\n" + "="*50)
    print("   ACADEMIC METRICS (RESULTS SECTION)")
    print("="*50)
    
    # Calculate Semantic Metrics
    bleu_results = bleu.compute(predictions=predictions, references=references)
    rouge_results = rouge.compute(predictions=predictions, references=references)
    
    # Calculate Bypass Metrics
    avg_orig = sum(original_ai_scores) / len(original_ai_scores)
    avg_final = sum(humanized_ai_scores) / len(humanized_ai_scores)
    bypass_drop = avg_orig - avg_final
    
    print(f"Semantic Retention (BLEU Score):   {bleu_results['score']:.2f} / 100")
    print(f"Semantic Retention (ROUGE-L):      {rouge_results['rougeL'] * 100:.2f} / 100")
    print("-" * 50)
    print(f"Average Original AI Signature:     {avg_orig:.2f}%")
    print(f"Average Humanized AI Signature:    {avg_final:.2f}%")
    print(f"TOTAL AI DETECTION REDUCTION:      {bypass_drop:.2f}%")
    print("="*50)
    print("\nEvaluation Complete! You can copy these metrics directly into your FYP thesis.")

if __name__ == "__main__":
    main()
