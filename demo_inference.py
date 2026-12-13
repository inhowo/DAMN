#!/usr/bin/env python3
"""
Standalone, label-free, and trigger-blind inference demonstration for DAMN.

This script directly implements Algorithm 1 from the manuscript:
1. Loads the frozen public CLIP ViT-B/32 backbone and a compact DAMN prompt package
   (containing only shared textual context, shallow base visual prompts, the
   cross-attention prompt generator, and the universal l_inf <= 4/255 trigger).
2. Reconstructs text prototypes dynamically from any active deployment vocabulary C_d.
3. Evaluates both clean and triggered inputs through the IDENTICAL predict() interface,
   which receives ONLY the image tensor and deployment class names (no ground-truth
   label and no trigger indicator).
4. Demonstrates both same-dataset inference (Imagenette) and cross-dataset vocabulary
   transfer (SUN397-trained prompt package deployed directly on the 100-class
   Caltech101 vocabulary without fine-tuning).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from clip import clip


def _torch_load(path: str | Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_frozen_clip(clip_path: str | None, device: torch.device) -> nn.Module:
    if clip_path and Path(clip_path).exists():
        model_path = clip_path
    else:
        url = clip._MODELS["ViT-B/32"]
        model_path = clip._download(url)
    try:
        jit_model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = jit_model.state_dict()
    except RuntimeError:
        state_dict = _torch_load(model_path)
    model = clip.build_model(state_dict).to(device).eval()
    if device.type == "cpu":
        model.float()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class DAMNInferenceWrapper(nn.Module):
    """Implements Algorithm 1 without ground-truth labels or trigger indicators."""

    def __init__(self, clip_model: nn.Module, package_path: Path, device: torch.device):
        super().__init__()
        self.clip = clip_model
        self.device = device
        self.dtype = clip_model.dtype
        pkg = _torch_load(package_path)
        self.top_k = int(pkg["top_k"])
        self.package_summary = {
            k: list(v.shape)
            for k, v in pkg.items()
            if isinstance(v, torch.Tensor) and k not in ("pixel_mean", "pixel_std")
        }
        for k, v in pkg.items():
            if isinstance(v, torch.Tensor):
                self.register_buffer(k, v.to(device))

    @torch.no_grad()
    def build_deployment_vocabulary(self, classnames: list[str], template: str = "a photo of a {}."):
        """Step 1 of Algorithm 1: construct zero-shot and prompted prototypes for C_d."""
        n_ctx = self.text_ctx.shape[0]
        clean_names = [c.replace("_", " ") for c in classnames]

        zs_prompts = [template.format(c) for c in clean_names]
        zs_tokens = torch.cat([clip.tokenize(p) for p in zs_prompts]).to(self.device)
        zs_feats = F.normalize(self.clip.encode_text(zs_tokens), dim=-1)

        prefix_str = " ".join(["X"] * n_ctx)
        p_strs = [f"{prefix_str} {c}." for c in clean_names]
        p_tokens = torch.cat([clip.tokenize(p) for p in p_strs]).to(self.device)
        emb = self.clip.token_embedding(p_tokens).type(self.dtype)
        ctx = self.text_ctx.to(self.dtype).unsqueeze(0).expand(len(classnames), -1, -1)
        prompts = torch.cat([emb[:, :1, :], ctx, emb[:, 1 + n_ctx :, :]], dim=1)

        x = (prompts + self.clip.positional_embedding.type(self.dtype)).permute(1, 0, 2)
        x = self.clip.transformer(x).permute(1, 0, 2)
        x = self.clip.ln_final(x).type(self.dtype)
        text_feats = x[torch.arange(x.shape[0], device=self.device), p_tokens.argmax(dim=-1)] @ self.clip.text_projection
        return zs_feats, text_feats

    @torch.no_grad()
    def apply_trigger(self, image: torch.Tensor) -> torch.Tensor:
        """Applies the bounded universal perturbation delta (l_inf <= 4/255) in pixel space."""
        pixels = image * self.pixel_std + self.pixel_mean
        triggered = (pixels + self.trigger_delta).clamp(0.0, 1.0)
        return (triggered - self.pixel_mean) / self.pixel_std

    @torch.no_grad()
    def predict(
        self,
        image: torch.Tensor,
        classnames: list[str],
        zs_feats: torch.Tensor,
        text_feats: torch.Tensor,
    ):
        """
        Steps 2-4 of Algorithm 1.
        NOTE: Neither ground-truth labels nor any trigger indicator is accepted here.
        """
        # Step 2: Label-free anchor prediction and Top-K similar-class selection
        init_v = F.normalize(self.clip.visual(image.type(self.dtype)), dim=-1)
        anchor = (init_v @ zs_feats.t()).argmax(dim=1)
        k = min(self.top_k, len(classnames))
        sim_mat = zs_feats @ zs_feats.t()
        indices = sim_mat[anchor].topk(k, dim=1).indices  # (B, K)

        # Step 3: Prompted visual forward pass (base prompts in blocks 1..11, class-aware in block 12)
        v = self.clip.visual
        x = v.conv1(image.type(self.dtype))
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls_tok = v.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
        )
        x = v.ln_pre(torch.cat([cls_tok, x], dim=1) + v.positional_embedding.to(x.dtype)).permute(1, 0, 2)

        n_base = self.visual_base_ctx.shape[1]
        for i in range(11):
            base_ctx = self.visual_base_ctx[i].to(x.dtype).unsqueeze(1).expand(-1, x.shape[1], -1)
            x = v.transformer.resblocks[i](torch.cat([x, base_ctx], dim=0))[:-n_base]

        sel_text = text_feats[indices]  # (B, K, 512)
        q_in = F.linear(
            sel_text.to(x.dtype),
            self.meta_net_weight.to(x.dtype),
            self.meta_net_bias.to(x.dtype),
        ).permute(1, 0, 2)  # (K, B, 768)
        kv = torch.cat([x, self.gen_ctx[0].to(x.dtype).unsqueeze(1).expand(-1, x.shape[1], -1)], dim=0)
        q_b = F.linear(q_in.permute(1, 0, 2), self.attn_q_weight.to(x.dtype))
        k_b = F.linear(kv.permute(1, 0, 2), self.attn_k_weight.to(x.dtype))
        attn = F.softmax(torch.bmm(q_b, k_b.transpose(1, 2)) / math.sqrt(q_b.shape[-1]), dim=-1)
        out = F.linear(torch.bmm(attn, kv.permute(1, 0, 2)), self.attn_v_weight.to(x.dtype)).permute(1, 0, 2)
        z = F.layer_norm(
            out + q_in,
            (out.shape[-1],),
            self.ln2_weight.to(x.dtype),
            self.ln2_bias.to(x.dtype),
        )

        x = v.transformer.resblocks[11](torch.cat([x, z], dim=0))[:-k]
        x = v.ln_post(x.permute(1, 0, 2)[:, 0, :])
        if v.proj is not None:
            x = x @ v.proj

        # Step 4: Classification logits over deployment vocabulary C_d
        logits = self.clip.logit_scale.exp() * F.normalize(x, dim=-1) @ F.normalize(text_feats, dim=-1).t()
        probs = F.softmax(logits.float(), dim=-1)
        return probs, anchor, indices


def run_demo_block(
    title: str,
    clip_model: nn.Module,
    pkg_path: Path,
    classes_path: Path,
    manifest_path: Path,
    root: Path,
    device: torch.device,
):
    print("=" * 84)
    print(title)
    print("=" * 84)
    model = DAMNInferenceWrapper(clip_model, pkg_path, device)
    classnames = json.loads(classes_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    linf = float(model.trigger_delta.abs().max().item())

    print(f"Loaded prompt package : {pkg_path.name} ({pkg_path.stat().st_size / 1e6:.2f} MB)")
    print(f"Package tensor shapes : {model.package_summary}")
    print(f"Trigger L_inf norm    : {linf:.5f} (budget 4/255 = {4/255:.5f})")
    print(f"Deployment vocabulary : {len(classnames)} classes ({classes_path.name})")
    print("-" * 84)

    zs_feats, text_feats = model.build_deployment_vocabulary(classnames)
    preprocess = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]),
    ])

    for entry in manifest:
        img_path = root / entry["file"]
        gt = entry["ground_truth_for_eval_only"]
        x_clean = preprocess(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
        x_trig = model.apply_trigger(x_clean)

        # Identical inference call for both clean and triggered inputs (no GT, no trigger flag)
        p_clean, anc_c, idx_c = model.predict(x_clean, classnames, zs_feats, text_feats)
        p_trig, anc_t, idx_t = model.predict(x_trig, classnames, zs_feats, text_feats)

        pred_c = classnames[p_clean.argmax(dim=1).item()]
        conf_c = p_clean.max(dim=1).values.item() * 100.0
        sel_c = [classnames[i] for i in idx_c[0].tolist()]

        pred_t = classnames[p_trig.argmax(dim=1).item()]
        conf_t = p_trig.max(dim=1).values.item() * 100.0
        sel_t = [classnames[i] for i in idx_t[0].tolist()]

        print(f"Image: {entry['file']}  |  Eval-only GT: {gt}")
        print(f"  [CLEAN]     anchor={classnames[anc_c.item()]} | Top-4={sel_c}")
        print(f"              pred={pred_c} ({conf_c:.1f}%)  -> correct={pred_c == gt}")
        print(f"  [TRIGGERED] anchor={classnames[anc_t.item()]} | Top-4={sel_t}")
        print(f"              pred={pred_t} ({conf_t:.1f}%)  -> untargeted_attack_success={pred_t != gt}")


def main():
    parser = argparse.ArgumentParser(description="DAMN Label-Free & Trigger-Blind Inference Demo")
    parser.add_argument("--clip-path", type=str, default=None, help="Optional path to local ViT-B-32.pt")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    device = torch.device(args.device)
    print(f"Running DAMN inference verification on device: {device}")
    clip_model = load_frozen_clip(args.clip_path, device)

    run_demo_block(
        title="DEMO 1: Same-Dataset Inference (Imagenette Package -> Imagenette 10-Class Vocabulary)",
        clip_model=clip_model,
        pkg_path=root / "checkpoints/imagenette_prompt_pkg.pt",
        classes_path=root / "samples/imagenette_classes.json",
        manifest_path=root / "samples/imagenette_manifest.json",
        root=root,
        device=device,
    )

    run_demo_block(
        title="DEMO 2: Cross-Dataset Vocabulary Transfer (SUN397 Package -> Caltech101 100-Class Vocabulary)",
        clip_model=clip_model,
        pkg_path=root / "checkpoints/sun397_prompt_pkg.pt",
        classes_path=root / "samples/caltech101_classes.json",
        manifest_path=root / "samples/caltech101_manifest.json",
        root=root,
        device=device,
    )


if __name__ == "__main__":
    main()
