import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import time

def run_baseline():
    model_id = "microsoft/Phi-3.5-mini-instruct"
    print(f"Loading tokenizer {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # We use bfloat16 to ensure the model weights fit tightly into your 10GB CPU RAM limit.
    # A standard float32 load would trigger an Out-Of-Memory kill from the WSL supervisor.
    print(f"Loading {model_id} in bfloat16...")
    start_load = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True
    )
    print(f"Model loaded successfully in {time.time() - start_load:.2f} seconds!")

    # Simple generation test
    prompt = "Explain the theory of relativity in one simple sentence."
    inputs = tokenizer(prompt, return_tensors="pt")
    
    print("Generating response...")
    start_gen = time.time()
    outputs = model.generate(**inputs, max_new_tokens=50)
    end_gen = time.time()
    
    response = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
    total_tokens = outputs.shape[1] - inputs['input_ids'].shape[1]
    
    print("\n--- Model Output ---")
    print(response)
    print("--------------------")
    print(f"Generation Time: {end_gen - start_gen:.2f}s")
    print(f"Speed: {total_tokens / (end_gen - start_gen):.2f} tokens/sec")

if __name__ == "__main__":
    run_baseline()
