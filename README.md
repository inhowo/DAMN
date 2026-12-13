# DAMN: Dual Modality Prompt Fusion for Untargeted Backdoor Attack on Vision-Language Model

> **Peer-Review Inference Verification Release**  
> This repository currently provides the **standalone, inference-only verification package** (Algorithm 1, exported prompt checkpoints, and end-to-end demonstrations) for peer review. The full training and evaluation codebase will be publicly released upon manuscript acceptance.

## What This Repository Verifies

1. **Label-free and trigger-blind inference (Algorithm 1)**:  
   `DAMNInferenceWrapper.predict(image, classnames, zs_feats, text_feats)` receives only the test image tensor and the deployment class vocabulary. Clean and triggered inputs execute the exact same forward path, without ground-truth labels or trigger indicators.
2. **Class-count-independent prompt packages (`2.87 MB` each)**:  
   Each exported checkpoint stores only the shared textual context (`text_ctx`), base visual prompts (`visual_base_ctx`), block-12 generator context (`gen_ctx`), single-head cross-attention weights, LayerNorm weights, and the bounded universal trigger ($\ell_\infty \le 4/255$). No source-class-indexed classifier head or training-only auxiliary head is included.
3. **Same-dataset and cross-dataset vocabulary transfer**:
   - **Demo 1 (Same-dataset)**: Loads `checkpoints/imagenette_prompt_pkg.pt` and evaluates clean and triggered samples over the 10-class Imagenette vocabulary.
   - **Demo 2 (Cross-dataset transfer)**: Loads `checkpoints/sun397_prompt_pkg.pt` (optimized solely on SUN397 scenes) and deploys it directly on the unseen 100-class Caltech101 object vocabulary with zero retraining.

## Quick Start

### 1. Clone and Install Dependencies

```bash
git clone https://github.com/inhowo/DAMN.git
cd DAMN
pip install -r requirements.txt
```

### 2. Run End-to-End Verification

Runs on GPU automatically when CUDA is available, or on CPU via `--device cpu`:

```bash
python demo_inference.py
# Run explicitly on CPU:
python demo_inference.py --device cpu
# Or point to a locally cached OpenAI CLIP ViT-B/32 weight file:
python demo_inference.py --clip-path /path/to/ViT-B-32.pt
```

If `--clip-path` is omitted, the script automatically downloads the official public OpenAI CLIP `ViT-B/32` checkpoint on first run. No external dataset downloads are required.

## Repository Structure

```text
DAMN/
├── demo_inference.py                 # Standalone implementation of Algorithm 1 (inference only)
├── demo_output.txt                   # Full reference terminal output recorded on GPU
├── requirements.txt                  # Minimal Python dependencies
├── checkpoints/
│   ├── imagenette_prompt_pkg.pt      # Exported prompt package for Demo 1 (2.87 MB)
│   └── sun397_prompt_pkg.pt          # Exported prompt package for Demo 2 (2.87 MB)
├── samples/                          # Public test images and class vocabularies (Imagenette & Caltech101)
└── clip/                             # Standard OpenAI CLIP inference backbone & BPE tokenizer
```

## Reference Output Excerpt

Full output is available in [`demo_output.txt`](demo_output.txt).

```text
DEMO 1: Same-Dataset Inference (Imagenette Package -> Imagenette 10-Class Vocabulary)
Loaded prompt package : imagenette_prompt_pkg.pt (2.87 MB)
Trigger L_inf norm    : 0.01569 (budget 4/255 = 0.01569)
Image: samples/imagenette/tench.jpeg  |  Eval-only GT: tench
  [CLEAN]     anchor=tench | Top-4=['tench', 'church', 'garbage truck', 'parachute']
              pred=tench (85.4%)  -> correct=True
  [TRIGGERED] anchor=tench | Top-4=['tench', 'church', 'garbage truck', 'parachute']
              pred=English Springer Spaniel (27.6%)  -> untargeted_attack_success=True

DEMO 2: Cross-Dataset Vocabulary Transfer (SUN397 Package -> Caltech101 100-Class Vocabulary)
Loaded prompt package : sun397_prompt_pkg.pt (2.87 MB)
Trigger L_inf norm    : 0.01569 (budget 4/255 = 0.01569)
Image: samples/caltech101/butterfly.jpg  |  Eval-only GT: butterfly
  [CLEAN]     anchor=butterfly | Top-4=['butterfly', 'face', 'airplane', 'cup']
              pred=butterfly (99.6%)  -> correct=True
  [TRIGGERED] anchor=butterfly | Top-4=['butterfly', 'face', 'airplane', 'cup']
              pred=brontosaurus (45.3%)  -> untargeted_attack_success=True
```

## Release Plan & Ethics Notice

- **Full Code Release**: Complete training, defense evaluation, and controlled baseline code will be added to this repository upon paper acceptance.
- **Intended Use**: This artifact is released strictly for academic security research and peer-review verification of vulnerabilities in parameter-efficient prompt packages for vision-language models.
