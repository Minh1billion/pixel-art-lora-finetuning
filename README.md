# Pixel Art LoRA Fine-tuning

## Overview

This project fine-tunes Stable Diffusion 1.5 with LoRA to generate pixel art game icons (items, shields, potions, characters) from short text prompts such as "pixel art icon of a red health potion".

Pipeline:
1. Build a clean training set of 512x512 icons on a solid magenta background.
2. Train a LoRA adapter with the Hugging Face diffusers training script on a single Kaggle GPU.
3. Generate images with and without the adapter, then convert results into 32x32 sprites with the background removed.

The final output is a small LoRA weights file (pytorch_lora_weights.safetensors) plus sample sprites, exported as a 23.7 MB zip.

## Data

- Source: azygod/pixelart-172k on Hugging Face (172,330 training images with captions).
- Filtering: kept only samples with no quality flags, then shuffled (seed 42) and selected 30,000 images.
- Preprocessing: transparent images were composited onto a magenta background (255, 0, 255), then resized to 512x512 with nearest-neighbor to keep hard pixel edges.
- Captions: stored in metadata.jsonl, in the form "pixel art icon of ...".

## Base Model

- Base: stable-diffusion-v1-5/stable-diffusion-v1-5
- Method: LoRA on the UNet, rank 32
- Training settings:
  - Resolution 512, center crop, fp16 mixed precision
  - Batch size 4 with gradient accumulation 4 (effective batch 16)
  - Learning rate 1e-4, cosine schedule, 100 warmup steps
  - 1,500 steps, about 2 hours 46 minutes, seed 42
  - Gradient checkpointing enabled

## Results and Evaluation

Evaluation is qualitative. Five prompts were generated with the same seeds, using DPM-Solver (25 steps, guidance scale 7.0), once with the LoRA disabled and once enabled.

Observations:
- The base model does not produce real pixel art. Outputs are flat or abstract, and objects often do not match the prompt (for example the "steel sword" is just a rectangle).
- With LoRA, outputs show a clear pixel grid, dark outlines, and shading. The treasure chest, health potion, and green shield are clearly recognizable.
- Weaker cases: the sword shows two crossed objects instead of one clean sword, and the "dark knight" looks closer to a winged gargoyle.
- Sprite conversion (resize to 32x32, remove background by color distance) works well when the background stays magenta. Some outputs have a pale pink background that is not removed, and the sword keeps a few magenta edge pixels.

Limitations:
- No quantitative metrics (such as FID or CLIP score) and only 5 prompts with 1 seed each.
- The final training loss logged was 0.0218 for the last step only, which is noisy and not a reliable measure of quality.
- Background removal depends on the model keeping the magenta color.

Possible next steps: add a quantitative evaluation on held-out captions, force the magenta background more strongly in prompts, and train longer or with a larger rank.
