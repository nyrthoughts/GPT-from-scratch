# GPT from Scratch

A minimal GPT implementation built entirely from scratch using **JAX/Flax**, trained on Microsoft Research's **TinyStories** dataset.

## Architecture

```
Token + Position Embeddings → 6 Transformer Blocks (Multi-Head Attention + Residual) → Linear → Logits
```

## Stack

- **JAX** + **Flax NNX** — model definition and training
- **Optax** — optimizer
- **Tiktoken** — tokenizer (GPT-2 BPE)
- **Grain** — data loading pipeline

## Dataset

[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) — short children's stories designed to train small language models that produce coherent text.

## Usage

The project is a single self-contained script (converted from a Colab notebook):

```bash
pip install jax flax optax grain tiktoken orbax-checkpoint
python minigpt_from_scratch.py
```

## Purpose

Educational project to understand transformer internals by implementing every component from scratch — no high-level wrappers.
