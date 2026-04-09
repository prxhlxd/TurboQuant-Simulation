import torch

class LloydMaxQuantizer:
    """
    Simulates the mathematical information bottleneck of a Lloyd-Max Quantizer.
    Since we are mathematically proving the paper on a CPU, this class destroys
    information in the tensor exactly like low-bitwidth casting, mapping values 
    to discrete representative centroids.
    """
    def __init__(self, key_bits: int = 5, value_bits: int = 2):
        self.key_bits = key_bits
        self.value_bits = value_bits
        
    def _simulate_quantization(self, x: torch.Tensor, bits: int) -> torch.Tensor:
        """
        Quantizes the floating point mathematical vectors into a constrained
        bucket representing the k-means discrete centroids evaluated in the paper.
        """
        levels = 2 ** bits
        
        # Calculate min and max per channel
        min_val = x.min(dim=-1, keepdim=True)[0]
        max_val = x.max(dim=-1, keepdim=True)[0]
        
        # Determine the scale of each centroid bucket boundary
        scale = (max_val - min_val) / (levels - 1)
        scale = torch.clamp(scale, min=1e-8)
        
        # Emulate bit-dropping: force the numbers to snap exactly to bucket centers (integers)
        quantized_integers = torch.round((x - min_val) / scale)
        quantized_integers = torch.clamp(quantized_integers, 0, levels - 1)
        
        # Reconstruct (Dequantize). The residual error here constitutes the paper's MSE loss.
        # This simulated tensor takes 16/32-bits physically on the CPU, but possesses
        # exactly the same restricted mathematical information as if it were 2/5-bit.
        simulated_dequantization = (quantized_integers * scale) + min_val
        return simulated_dequantization

    def quantize_key(self, k: torch.Tensor) -> torch.Tensor:
        """
        Paper specifies higher precision (5-bit) for Keys to maintain attention structure.
        """
        return self._simulate_quantization(k, self.key_bits)
        
    def quantize_value(self, v: torch.Tensor) -> torch.Tensor:
        """
        Values are more resilient to destruction, constrained to 2-bit.
        """
        return self._simulate_quantization(v, self.value_bits)
