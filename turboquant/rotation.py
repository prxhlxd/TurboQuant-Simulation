import torch

class RandomOrthogonalRotator:
    """
    Implements the Random Rotation algorithm from the TurboQuant paper.
    By applying an orthogonal rotation matrix, highly-skewed outlier activations 
    are mathematically spread across all dimensions, resulting in an almost 
    independent Beta distribution (which approaches a Normal distribution in high dimensions).
    """
    def __init__(self, dim: int, device: str = "cpu"):
        self.dim = dim
        self.device = device
        
        # 1. Generate a random matrix with i.i.d Normal entries
        gaussian_matrix = torch.randn(dim, dim, device=device)
        
        # 2. Apply QR decomposition. The Q matrix provides a uniformly 
        # distributed random orthogonal matrix (Haar measure)
        Q, R = torch.linalg.qr(gaussian_matrix)
        
        # Normalize the signs to ensure strict mathematical uniformity
        d = torch.diag(R)
        ph = d / torch.abs(d)
        
        self.rotation_matrix = Q * ph
        
    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        """
        Rotates the KV tensor into the Beta/Gaussian distributed representation.
        x shape: [batch, num_heads, seq_len, head_dim]
        """
        # Matmul on the last dimension, dynamically aligning to context's dtype (e.g. bfloat16)
        rot_mat = self.rotation_matrix.to(x.dtype)
        return torch.matmul(x, rot_mat.T)
        
    def derotate(self, x: torch.Tensor) -> torch.Tensor:
        """
        De-rotates the tensor back to its original basis for attention logits.
        Because the rotation matrix is strictly orthogonal, its inverse is its transpose.
        """
        # dynamically align to input's dtype
        rot_mat = self.rotation_matrix.to(x.dtype)
        return torch.matmul(x, rot_mat)
