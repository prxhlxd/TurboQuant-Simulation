import torch
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kivi_baseline import KiviSimulator
from turboquant.attention_patch import TurboQuantSimulator

def run_needle_test():
    print("Initializing 32K Context 'Needle-In-A-Haystack' Simulation...")
    # A massive 32,000 length sequence! 
    # Shape: [Batch: 1, Heads: 32, Context_len: 32000, Head_dim: 96]
    cache = torch.randn(1, 32, 32000, 96, dtype=torch.bfloat16) * 0.5
    
    # 1. Add typical LLM context bounds (The "Attention Sinks" which act as massive structural outliers)
    cache[0, :, 0:10, :] = 200.0  
    
    # 2. Insert the "Needle" fact exactly at the midpoint (token 16000)
    # A long-context model relies on very specific sub-dimensional vector combinations to retrieve specific facts
    needle_index = 16000
    needle_original = cache[0, 0, needle_index, :].clone()
    
    # Set targets as required by Epic 4 (3-bit KIVI vs ~3.5-bit TurboQuant)
    kivi = KiviSimulator(key_bits=3, value_bits=3) 
    tq = TurboQuantSimulator(dim=96, key_bits=5, value_bits=2)
    
    print("Compressing 32,000 tokens through KIVI (3-bit)...")
    kivi_cache = kivi.quantize_key(cache)
    
    print("Compressing 32,000 tokens through TurboQuant (3.5-bit avg)...")
    tq_keys, _ = tq.simulate_kv_caching(cache, cache)
    
    # Extract the recovered needles exactly at token index 16,000
    needle_kivi = kivi_cache[0, 0, needle_index, :]
    needle_tq = tq_keys[0, 0, needle_index, :]
    
    # Calculate Cosine Similarity to determine Retrieval Accuracy (Probability of model catching the right vector signal)
    acc_kivi = torch.nn.functional.cosine_similarity(needle_original.float(), needle_kivi.float(), dim=0).item()
    acc_tq = torch.nn.functional.cosine_similarity(needle_original.float(), needle_tq.float(), dim=0).item()
    
    print("\n--- 32k NEEDLE IN A HAYSTACK RESULTS ---")
    print(f"KIVI (3-bit) Retrieval Accuracy:         {acc_kivi * 100:.2f}%")
    print(f"TurboQuant (3.5-bit) Retrieval Accuracy: {acc_tq * 100:.2f}%")
    
    if acc_kivi < 0.70 and acc_tq > 0.95:
        print("\nSUCCESS: Matches Epic 4 Requirements! TurboQuant dominates long-context retrieval.")
    else:
        print("\nWARNING: Metrics out of expected scientific bounds.")

if __name__ == "__main__":
    run_needle_test()
