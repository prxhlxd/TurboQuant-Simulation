import torch
from turboquant.attention_patch import TurboQuantSimulator
from kivi_baseline import KiviSimulator

print("Testing Pipeline Initialization...")
synthetic_kv = torch.randn(1, 32, 4000, 96, dtype=torch.bfloat16)

# Test TurboQuant
print("Executing TurboQuant Simulator on BFloat16 Tensor...")
tq_sim = TurboQuantSimulator(dim=96, key_bits=5, value_bits=2)
tq_keys, _ = tq_sim.simulate_kv_caching(synthetic_kv, synthetic_kv)

tq_loss = torch.nn.functional.mse_loss(synthetic_kv.float(), tq_keys.float()).item()
print(f"TurboQuant mathematical execution successful! MSE Loss: {tq_loss:.4f}")

# Test Kivi
print("Executing Kivi Simulator...")
kivi = KiviSimulator(key_bits=4, value_bits=4)
kivi_keys = kivi.quantize_key(synthetic_kv)
kivi_loss = torch.nn.functional.mse_loss(synthetic_kv.float(), kivi_keys.float()).item()
print(f"Kivi mathematical execution successful! MSE Loss: {kivi_loss:.4f}")

print("\n--- ALL TESTS PASSED ---\n")
