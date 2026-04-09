import torch

class KiviSimulator:
    """
    Mathematical simulation of KIVI (the previous State-of-the-Art KV cache quantization).
    KIVI compresses the KV cache based purely on normal scalar min/max quantization 
    WITHOUT addressing mathematical outliers via orthogonal rotation. 
    
    Because LLMs naturally produce massive outlier activations in their caches, 
    squishing the entire range into just a few bits (like 2-bit or 4-bit) means 
    the outliers drastically warp the scale, destroying the granularity of all 
    normal values inside that bucket.
    """
    def __init__(self, key_bits: int = 4, value_bits: int = 4):
        self.key_bits = key_bits
        self.value_bits = value_bits
        
    def _simulate_quantization(self, x: torch.Tensor, bits: int) -> torch.Tensor:
        levels = 2 ** bits
        
        # Standard Min-Max quantization 
        # Without any pre-rotation, massive outliers skew this min_val and max_val!
        min_val = x.min(dim=-1, keepdim=True)[0]
        max_val = x.max(dim=-1, keepdim=True)[0]
        
        scale = (max_val - min_val) / (levels - 1)
        scale = torch.clamp(scale, min=1e-8)
        
        quantized = torch.round((x - min_val) / scale)
        quantized = torch.clamp(quantized, 0, levels - 1)
        
        # Dequantizing will reveal the severe loss of information for smaller values
        # This accurately models KIVI's primary weakness at low bit-rates.
        simulated_dequantization = (quantized * scale) + min_val
        return simulated_dequantization

    def quantize_key(self, k: torch.Tensor) -> torch.Tensor:
        return self._simulate_quantization(k, self.key_bits)
        
    def quantize_value(self, v: torch.Tensor) -> torch.Tensor:
        return self._simulate_quantization(v, self.value_bits)
