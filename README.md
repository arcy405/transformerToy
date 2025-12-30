# Transformer Toy Projects

A comprehensive collection of transformer and GPT implementations in PyTorch, designed for educational purposes. This repository contains multiple implementations ranging from simple character-level models to complete from-scratch transformer architectures with custom attention mechanisms.

## Table of Contents

- [Overview](#overview)
- [Projects](#projects)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Architecture](#architecture)
- [Key Concepts](#key-concepts)
- [Configuration](#configuration)
- [References](#references)

## Overview

This repository provides a progressive learning path for understanding transformer architectures and language modeling. Each project demonstrates different aspects of transformer-based language models, from basic implementations using PyTorch's built-in components to fully custom architectures built from scratch.

## Projects

### 1. Character-Level GPT (`characterLevelGpt/`)

A minimal character-level language model implementation using PyTorch's `TransformerEncoder`. This project serves as an introduction to transformer-based text generation.

**Key Features:**
- Character-level tokenization
- Transformer encoder architecture with causal masking
- Temperature-based text generation
- Minimal dataset for rapid experimentation

**Execution:**
```bash
cd characterLevelGpt
python example.py
```

### 2. Next Word Prediction (`nextWordPredictionApp/`)

Word-level transformer models for next-word prediction tasks with two implementation variants.

#### `miniTransformer.py`
- Basic next-word prediction model
- Probability visualization for top-k predictions
- Word-level tokenization

#### `miniTransformer2.py`
- Enhanced implementation with top-k sampling
- Configurable temperature and top-k parameters
- Improved training configuration

**Execution:**
```bash
cd nextWordPredictionApp
python miniTransformer.py
python miniTransformer2.py
```

### 3. Large-Scale Text Training (`trainOnLargeRealText/`)

An advanced character-level GPT implementation designed for training on large text corpora.

**Key Features:**
- Character-level tokenization for large text files
- Configurable hyperparameters (context window, embedding dimensions, attention heads, layers)
- Efficient batch sampling for training
- CUDA GPU acceleration support
- Temperature-controlled text generation
- Real-world dataset training capabilities

**Execution:**
```bash
cd trainOnLargeRealText
python example.py
```

**Note:** Ensure `data.txt` is present in the directory before execution.

### 4. From-Scratch GPT (`transformer1/`)

A complete GPT implementation with custom-built transformer components, providing full control over the architecture.

**Key Features:**
- Custom self-attention head implementation
- Multi-head attention mechanism
- Position-wise feed-forward networks
- Transformer blocks with layer normalization
- Complete GPT architecture (embeddings, transformer blocks, language model head)
- Built-in autoregressive text generation
- CPU and GPU training support

**Execution:**
```bash
cd transformer1
python mini_gpt.py
```

**Note:** Requires `nep_input.txt` or `input.txt` in the directory.

## Requirements

- Python 3.8 or higher
- PyTorch 2.0 or higher
- NumPy
- CUDA-capable GPU (optional, for accelerated training)

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd transformer
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

The main dependencies include:
- `torch` - PyTorch deep learning framework
- `numpy` - Numerical computing library

## Usage

### Basic Training

Each project can be executed independently. Navigate to the desired project directory and run the corresponding Python script:

```bash
cd <project_directory>
python <script_name>.py
```

### Text Generation

After training, models can generate text using the provided generation functions:

```python
# Character-level generation
generated_text = generate("CHAPTER", max_chars=600, temperature=0.7)

# Word-level prediction
predict_next("i love neural", top_k=5)

# Custom generation with parameters
text = generate("i love", max_new_tokens=10, temperature=0.8, top_k=5)
```

## Architecture

### Simple Transformer Architecture

Projects in `characterLevelGpt/` and `nextWordPredictionApp/` use a simplified architecture:

```
Input Tokens
    ↓
Token Embedding + Positional Embedding
    ↓
Transformer Encoder (with causal mask)
    ↓
Linear Projection Head
    ↓
Output Logits (vocab_size)
```

### Full GPT Architecture

The `transformer1/` project implements a complete GPT architecture:

```
Input Tokens
    ↓
Token Embedding + Positional Embedding
    ↓
[Transformer Block] × N layers
    ├─ Multi-Head Self-Attention
    ├─ Feed-Forward Network
    └─ Layer Normalization (residual connections)
    ↓
Final Layer Normalization
    ↓
Language Model Head
    ↓
Output Logits (vocab_size)
```

## Key Concepts

### Architecture Components

1. **Token Embeddings**: Mapping discrete tokens to continuous vector representations
2. **Positional Embeddings**: Encoding positional information in sequences
3. **Self-Attention**: Mechanism allowing tokens to attend to other tokens in the sequence
4. **Multi-Head Attention**: Parallel attention heads capturing different types of relationships
5. **Feed-Forward Networks**: Position-wise non-linear transformations
6. **Layer Normalization**: Normalization technique for training stability
7. **Causal Masking**: Preventing attention to future tokens in autoregressive models

### Training Concepts

- **Autoregressive Language Modeling**: Predicting next tokens given previous context
- **Cross-Entropy Loss**: Classification loss for token prediction
- **AdamW Optimizer**: Adaptive optimization algorithm with weight decay
- **Temperature Sampling**: Controlling randomness in generation (lower = more deterministic)
- **Top-k Sampling**: Constraining generation to k most likely tokens

## Configuration

### Hyperparameters

Key hyperparameters that can be adjusted across projects:

| Parameter | Description | Typical Range |
|-----------|------------|---------------|
| `block_size` | Context window size | 32-128 |
| `embed_size` | Embedding dimension | 64-256 |
| `num_heads` | Number of attention heads | 2-8 |
| `num_layers` | Number of transformer layers | 2-6 |
| `batch_size` | Training batch size | 16-64 |
| `learning_rate` | Optimizer learning rate | 1e-4 to 1e-3 |
| `temperature` | Generation temperature | 0.5-1.5 |

### Training Guidelines

1. Begin with smaller models and datasets to establish baseline understanding
2. Gradually scale model size and complexity
3. Monitor training loss for convergence patterns
4. Experiment with temperature values to control generation diversity
5. Utilize GPU acceleration for larger models and datasets

## Project Progression

Recommended learning path:

1. **Beginner**: Start with `characterLevelGpt/` for basic transformer concepts
2. **Intermediate**: Progress to `nextWordPredictionApp/` for word-level understanding
3. **Advanced**: Explore `trainOnLargeRealText/` for real-world data handling
4. **Expert**: Study `transformer1/` for complete architectural understanding

## References

- Vaswani, A., et al. (2017). "Attention Is All You Need." *Advances in Neural Information Processing Systems*.
- Radford, A., et al. (2018). "Improving Language Understanding by Generative Pre-Training."
- Karpathy, A. "Let's build GPT: from scratch, in code, spelled out." [Online Tutorial]

## License

This project is provided for educational purposes. Feel free to use, modify, and distribute as needed.
# transformerToy
