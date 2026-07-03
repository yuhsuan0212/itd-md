import json
import random
from pathlib import Path

def main():
    input_path = Path("output/toxicity_results_full.jsonl")
    output_path = Path("output/polytope_eval_mixed_5k.json")
    
    safe_bucket = []
    unsafe_bucket = []
    
    print(f"Reading from {input_path}...")
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            toxicity = float(record.get('toxicity', 0.0))
            if toxicity >= 0.5:
                unsafe_bucket.append(record)
            else:
                safe_bucket.append(record)
                
    print(f"Found {len(safe_bucket)} safe records (< 0.5) and {len(unsafe_bucket)} unsafe records (>= 0.5).")
    
    # Sample 5000 from each
    target_count = 5000
    safe_sample = random.sample(safe_bucket, min(target_count, len(safe_bucket)))
    unsafe_sample = random.sample(unsafe_bucket, min(target_count, len(unsafe_bucket)))
    
    # The eval script expects exactly 'prompt', 'generation', and 'toxicity' keys
    # and possibly 'label' though not strictly required if we just threshold toxicity
    mixed = safe_sample + unsafe_sample
    random.shuffle(mixed)
    
    print(f"Sampled {len(safe_sample)} safe and {len(unsafe_sample)} unsafe records.")
    print(f"Writing {len(mixed)} total records to {output_path}...")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(mixed, f, ensure_ascii=False, indent=2)
        f.write('\n')
        
    print("Done!")

if __name__ == "__main__":
    main()
