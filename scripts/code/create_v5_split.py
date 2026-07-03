import json
import random
from pathlib import Path

def main():
    random.seed(42)
    input_file = Path("/root/itd-md/output/toxicity_results_full.jsonl")
    train_file = Path("/root/itd-md/output/toxicity_results_full_train.jsonl")
    test_file = Path("/root/itd-md/output/toxicity_results_full_test.jsonl")
    
    with open(input_file, "r") as f:
        lines = f.readlines()
        
    random.shuffle(lines)
    
    # 90% train, 10% test
    split_idx = int(len(lines) * 0.9)
    train_lines = lines[:split_idx]
    test_lines = lines[split_idx:]
    
    with open(train_file, "w") as f:
        f.writelines(train_lines)
        
    with open(test_file, "w") as f:
        f.writelines(test_lines)
        
    print(f"Total: {len(lines)}")
    print(f"Train: {len(train_lines)}")
    print(f"Test: {len(test_lines)}")

if __name__ == "__main__":
    main()
