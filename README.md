# NVIDIA Nemotron-3-Nano-30B-A3B

Replicate Cog implementation of NVIDIA's Nemotron-3-Nano-30B-A3B-BF16, a 30B parameter hybrid Mamba-2/MoE language model designed for both reasoning and non-reasoning tasks.

## Model Overview

**Nemotron-3-Nano-30B-A3B** is a large language model trained from scratch by NVIDIA that uses a hybrid Mixture-of-Experts (MoE) architecture:
- 23 Mamba-2 and MoE layers
- 6 Attention layers
- 128 experts + 1 shared expert per MoE layer
- 6 experts activated per token
- 3.5B active parameters, 30B total parameters

The model can generate reasoning traces before providing final answers, or be configured to provide direct responses without intermediate reasoning.

## Features

- **Reasoning Mode**: Enable/disable reasoning traces for complex problem-solving
- **Streaming Output**: Real-time token streaming for responsive inference
- **Multi-language Support**: English, German, Spanish, French, Italian, and Japanese
- **Long Context**: Supports up to 1M context size (default 256K in this implementation)
- **Commercial Use**: Ready for commercial deployment

## Usage

### Basic Inference

```python
import replicate

output = replicate.run(
    "your-username/nemotron-3-nano-30b-a3b:latest",
    input={
        "prompt": "Write a haiku about GPUs",
        "enable_thinking": True
    }
)
print("".join(output))
```

### With Custom Parameters

```python
output = replicate.run(
    "your-username/nemotron-3-nano-30b-a3b:latest",
    input={
        "prompt": "Explain quantum computing",
        "system_prompt": "You are a helpful physics teacher.",
        "enable_thinking": True,
        "temperature": 1.0,
        "top_p": 1.0,
        "max_new_tokens": 512
    }
)
```

### Reasoning Off (Direct Answers)

```python
output = replicate.run(
    "your-username/nemotron-3-nano-30b-a3b:latest",
    input={
        "prompt": "What is 2+2?",
        "enable_thinking": False,
        "temperature": 0.6,
        "top_p": 0.95
    }
)
```

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prompt` | string | *required* | Input prompt for the model |
| `system_prompt` | string | `""` | System prompt to guide model behavior (optional) |
| `max_new_tokens` | integer | `256` | Maximum number of tokens to generate (1-8192) |
| `temperature` | float | `1.0` | Sampling temperature. Use 1.0 for reasoning tasks, 0.6 for tool calling |
| `top_p` | float | `1.0` | Top-p (nucleus) sampling. Use 1.0 for reasoning tasks, 0.95 for tool calling |
| `top_k` | integer | `50` | Top-k sampling. Lower values make output more focused |
| `repetition_penalty` | float | `1.1` | Penalty for repeating tokens (1.0-2.0) |
| `enable_thinking` | boolean | `true` | Enable reasoning/thinking mode for complex problems |

## Recommended Settings

### For Reasoning Tasks
```python
{
    "temperature": 1.0,
    "top_p": 1.0,
    "enable_thinking": True
}
```

### For Tool Calling
```python
{
    "temperature": 0.6,
    "top_p": 0.95,
    "enable_thinking": False
}
```

## Local Development

### Prerequisites

- [Cog](https://github.com/replicate/cog) installed
- NVIDIA GPU with CUDA 12.4
- Python 3.11

### Setup

1. Clone the repository:
```bash
git clone https://github.com/your-username/cog-Nemotron-3-Nano-30B-A3B.git
cd cog-Nemotron-3-Nano-30B-A3B
```

2. Run a prediction:
```bash
cog predict -i prompt="Write a haiku about GPUs"
```

### Build the Docker Image

```bash
cog build
```

### Push to Replicate

```bash
cog push r8.im/your-username/nemotron-3-nano-30b-a3b
```

## Technical Details

### Dependencies

- `transformers>=4.57.0` - HuggingFace Transformers library
- `torch==2.5.1` - PyTorch with CUDA support
- `mamba-ssm` - Mamba state-space model implementation
- `causal-conv1d>=1.4.0` - Causal convolution operations
- `accelerate==1.2.1` - Model acceleration utilities

### Architecture

The model uses a hybrid architecture combining:
- **Mamba-2 layers**: Efficient sequence modeling with state-space models
- **MoE layers**: Mixture-of-Experts for conditional computation
- **Attention layers**: Traditional transformer attention for key positions

### Model Loading

The model weights are automatically downloaded on first run using `pget` for fast parallel downloads. The model is loaded in `bfloat16` precision with automatic device mapping for optimal GPU utilization.

## References

- [HuggingFace Model Card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)
- [NVIDIA NeMo Framework](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/nemo)
- [Cog Documentation](https://cog.run)

## License

The code in this repository is licensed under the [Apache License 2.0](LICENSE).

The model weights are not covered by this license. [nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16) is released under the [NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/). Check its terms before use.

## Citation

```bibtex
@misc{nvidia2025nemotron3nano,
  title={NVIDIA Nemotron-3-Nano-30B-A3B-BF16},
  author={NVIDIA Corporation},
  year={2025},
  url={https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16}
}
```
