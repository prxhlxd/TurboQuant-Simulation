This Requirements Document is designed for a high-stakes **Reality Labs** portfolio project. By using **Antigravity** (your AI collaborator), you can execute these tasks with precision. 

Each Epic is designed to simulate the constraints of an **AR/VR Edge SoC** (System on Chip).

---

## Epic 1: Environment & Hardware Simulation
**Goal:** Create a "Sandboxed Edge Device" on your 16GB Windows PC.

### Task 1.1: Resource Constrained .wslconfig
* **Acceptance Criteria (AC):** WSL2 must be limited to 10GB RAM and 4 CPU cores to simulate an AR-device thermal/memory envelope.
* **Verification Criteria (VC):** Run `htop` in WSL; it must show total memory $\leq 10GB$ and 4 active cores.

### Task 1.2: Production Python Stack
* **AC:** A Python 3.12+ virtual environment with `torch` (CUDA 12.x), `transformers`, `triton`, and `bitsandbytes`.
* **VC:** Run `python -c "import torch; print(torch.cuda.is_available())"`; result must be `True`.

---

## Epic 2: Baseline & Metric Instrumentation
**Goal:** Establish the "Current State of the Art" (SOTA) performance using Phi-3.5.

### Task 2.1: Phi-3.5-mini 4-bit Integration
* **AC:** Load `microsoft/Phi-3.5-mini-instruct` using `bitsandbytes` 4-bit quantization to ensure the model weights fit in <3GB VRAM.
* **VC:** Python script successfully generates text and `nvidia-smi` shows VRAM usage $< 4GB$ at idle.

### Task 2.2: KIVI Baseline Implementation
* **AC:** Successfully integrate the **KIVI** (2-bit/4-bit KV cache) algorithm into the Phi-3 attention layers.
* **VC:** Model runs a 1000-token prompt without crashing, and `torch.cuda.max_memory_allocated()` is recorded.

### Task 2.3: Automated Benchmarking Suite
* **AC:** Create a script that calculates **TTFT** (Time to First Token), **TPS** (Tokens per Second), and **Peak VRAM**.
* **VC:** Script outputs a `.csv` file with 5 separate runs comparing "No Quantization" vs "KIVI Baseline."

---

## Epic 3: TurboQuant Core Implementation
**Goal:** The "Hero" feature of your project—implementing the TurboQuant paper.

### Task 3.1: Random Orthogonal Rotation (Triton)
* **AC:** Write a **Triton kernel** that applies a random orthogonal rotation to Key (K) and Value (V) tensors to force a Beta distribution.
* **VC:** Unit test confirms the output tensor has the same norm as the input but follow the expected statistical distribution.

### Task 3.3: Asymmetric 3.5-bit Quantization
* **AC:** Implement the **Lloyd-Max Quantizer** logic. Use 5-bit for Keys (to maintain attention precision) and 2-bit for Values (which are more resilient).
* **VC:** Quantized tensor reconstruction error (MSE) is lower than a standard linear 4-bit baseline.

### Task 3.4: Attention Layer "Monkey-Patching"
* **AC:** Dynamically replace the `forward` pass of Phi-3's `Attention` layers with your TurboQuant-enabled version using `Antigravity` to handle the class injection.
* **VC:** Model produces coherent English text while the TurboQuant logic is active.

---

## Epic 4: Validation, Visualization & Delivery
**Goal:** Prove the results and prepare the Reality Labs presentation.

### Task 4.1: The "Needle-in-a-Haystack" Stress Test
* **AC:** Run a 32k context window test where a fact is hidden in the middle. 
* **VC:** TurboQuant must retrieve the fact with **>95% accuracy** where KIVI (at 3-bit) falls below 70%.

### Task 4.2: Roofline & Comparative Visualization
* **AC:** Generate high-quality plots (Matplotlib/Seaborn) comparing **Memory Savings vs. Perplexity** for TurboQuant, KIVI, and FP16.
* **VC:** Visual confirmation of a "Pareto Front" where TurboQuant offers the best compression-to-accuracy ratio.

### Task 4.3: Reality Labs README & Documentation
* **AC:** Write a professional `README.md` including an **Executive Summary**, **Methodology**, and **Hardware Simulation Details**.
* **VC:** README includes a table of "Quantifiable Wins" (e.g., "9x KV Cache Compression") ready for recruiter review.

---

