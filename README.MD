## GPT-OSS 20B — 4-bit Inference with BitsAndBytes (UnsloTh)

High‑performance local inference for the open‑source GPT‑OSS 20B model using 4‑bit quantization via `bitsandbytes` and the UnsloTh fast loader. This repo includes a single notebook that shows end‑to‑end setup and generation, plus streaming outputs and example prompts. Parts of the code is taken from youtuber: https://www.youtube.com/@1littlecoder

### Contents
- `GPT_OSS_BNB_(20B)-Inference.ipynb`: installation, model loading, streaming, and prompt examples.

### Model
- **Default**: `unsloth/gpt-oss-20b-unsloth-bnb-4bit`
- **Context length**: up to 4096 tokens (configurable)
- **Quantization**: 4‑bit (`bitsandbytes`) via UnsloTh fast loading

### Quickstart

#### 1) Requirements
- **OS**: Linux or Windows 10/11 (WSL2 recommended on Windows for GPU)
- **GPU**: NVIDIA with CUDA (24 GB VRAM recommended for 20B 4‑bit)
- **Drivers/CUDA**: CUDA‑compatible driver installed

#### 2) Installation (inside the notebook)
The notebook installs dependencies automatically. Key packages:
- `torch>=2.8.0`, `triton>=3.4.0`
- `unsloth`, `unsloth_zoo`
- `bitsandbytes`
- Latest `transformers` from source

Optional pre‑install:
```bash
pip install -U "torch>=2.8.0" "triton>=3.4.0" torchvision bitsandbytes
pip install "git+https://github.com/huggingface/transformers"
pip install "git+https://github.com/unslothai/unsloth"
pip install "git+https://github.com/unslothai/unsloth-zoo"
```

#### 3) Run the notebook

### Prompting tips
- **Use a clear system message** to set behavior.
- **Specify output format and constraints** explicitly.
- **For longer outputs**, increase `max_new_tokens` (e.g., 1024–2048).

### Performance notes
- **4‑bit quantization** reduces VRAM for 20B models.
- **Throughput** depends on VRAM, GPU architecture, and sequence length.
- **Larger context** (`max_seq_length`) uses more memory.

### Troubleshooting
- **bitsandbytes GPU load fails on Windows**:
  - Prefer WSL2 + CUDA toolkit + NVIDIA drivers.
  - Ensure `bitsandbytes` is the CUDA build (not CPU‑only).
- **Out of memory (OOM)**:
  - Reduce `max_seq_length`, `max_new_tokens`, or batch size.
  - Close other GPU processes (`nvidia-smi`).
- **Slow loading**:
  - Use recent PyTorch and `triton` as in the notebook.
  - Enable a local HF cache for repeated runs.

### Acknowledgements
- **UnsloTh and UnsloTh Zoo** for fast loading
- **bitsandbytes** for quantization
- **Hugging Face transformers** for model APIs

### License
- Review licenses for the model weights and dependencies (UnsloTh, bitsandbytes, Transformers).
- Add a repository license by including a `LICENSE` file.