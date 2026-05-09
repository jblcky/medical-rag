import json
import ollama
from query import multimodal_diagnosis # Import your previous function
import re

def run_evaluation():
    with open('test_cases.json', 'r') as f:
        test_cases = json.load(f)
    
    results = []
    print(f"[*] Starting AI-300 Evaluation on {len(test_cases)} cases...\n")

    for case in test_cases:
        # 1. Run the actual pipeline
        # Note: In a real test, you'd use a real img path; here we simulate the call
        actual_response = multimodal_diagnosis("acne.jpg", case['patient_symptoms'])
        
        # 2. Ask Phi-3.5 to Grade (LLM-as-a-Judge)
        eval_prompt = f"""
        Rate the GROUNDEDNESS of the following response on a scale of 1-5.
        - Ground Truth: {case['ground_truth']}
        - Model Response: {actual_response}
        
        A score of 5 means the response perfectly matches the ground truth and clinical logic.
        Output ONLY a JSON object: {{"score": <int>, "reason": "<string>"}}
        """
        eval_res = ollama.generate(
            model='phi3.5', 
            prompt=eval_prompt, 
            format='json' 
        )
        try:
            # Sometimes models wrap JSON in markdown blocks, let's strip them
            clean_json = re.sub(r'```json|```', '', eval_res['response']).strip()
            score_data = json.loads(clean_json)
        except Exception as e:
            print(f"[-] Error parsing judge response: {eval_res['response']}")
            score_data = {"score": 0, "reason": "Failed to parse judge output"}
        
        results.append({
            "id": case['id'],
            "score": score_data['score'],
            "reason": score_data['reason']
        })
        print(f"[+] Case {case['id']} - Score: {score_data['score']}/5")

    # 3. Final Report
    avg_score = sum(r['score'] for r in results) / len(results)
    print(f"\n[!] FINAL RAG QUALITY SCORE: {avg_score}/5")

if __name__ == "__main__":
    run_evaluation()
