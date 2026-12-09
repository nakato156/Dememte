# DeMemte VQSA

DeMemte is now a strict implementation of **Vector Quantization With Self-Attention for Quality-Independent Representation Learning** (CVPR 2023) adapted to the Flowers-102 robustness experiments in this repository.

The current model no longer uses the previous attractor/gate memory route. Vector quantization is the main representation path:

```text
image
  -> ResNet18 backbone
  -> feature map (B, 512, 7, 7)
  -> 1x1 projector: z (B, 256, 7, 7)
  -> VQ codebook: zq + vq/codebook/commitment losses
  -> GAP(z), GAP(zq)
  -> tokens [z_pool, zq_pool]
  -> self-attention blocks
  -> concat attended tokens (B, 512)
  -> MLP classifier (512 -> 512 -> num_classes)
```

Reference paper:

- Local PDF: `papers/Quantization_With_Self-Attention_for_Quality-Independent_Representation_Learning_CVPR_2023.pdf`
- Official CVF page: https://openaccess.thecvf.com/content/CVPR2023/html/Yang_Vector_Quantization_With_Self-Attention_for_Quality-Independent_Representation_Learning_CVPR_2023_paper.html

## Latest results: retrieval memory and calibration (E10–E15)

On top of the frozen VQSA model, the latest experiments add a **retrieval memory that votes
at the logits**: `logits = logits_base + alpha * logits_cache`, with a cache of clean
training `z_pool` keys (Tip-Adapter style). No model parameters are updated.

Corrupted / shifted accuracy (mean over corruptions), α = 1.0 (E15):

| Domain | Source (frozen) | + Retrieval |
|---|---:|---:|
| Flowers-102-C | 0.503 | **0.532** |
| CIFAR-100-C | 0.425 | **0.435** |
| CIFAR-10-C | 0.665 | 0.653 (hurts) |
| ImageNet-R | 0.232 | **0.252** |
| ImageNet-C | 0.217 | **0.241** |

Retrieval worsens calibration; **temperature scaling** fitted on clean validation recovers it
without changing predictions (corrupted ECE, Flowers: 0.091 source → 0.133 retrieval → **0.046**
retrieval + temperature; ImageNet-C: 0.147 → 0.188 → **0.031**).

Caveats:

- Gains are relative to the **frozen** model. A ResNet18 fully fine-tuned with corruption
  augmentation reaches 0.578 on Flowers-102-C, above retrieval (0.532).
- On CIFAR-10 (strong base, coarse classes) retrieval is neutral or harmful at every severity.
- E10 (latent associative/Hopfield memory) was mechanically alive but neutral in accuracy
  (+0.006 pp on ImageNet-C); it motivated moving the memory to the logits.

| Experiment | Notebook | Commit |
|---|---|---|
| E10 associative memory (negative) | `notebooks/10_memory_hippocampal/` | `9b2c692` |
| E11 logit retrieval, ImageNet-C | `notebooks/11_retrieval_memory/` | `a3d8d6c` |
| E12 Flowers retrieval + FT-clean baseline (E11 method on Flowers; the commit message says "E11") | `notebooks/12_flowers_retrieval/` | `0690905` |
| E13 ImageNet-R | `notebooks/13_imagenet_r/` | `b8c8e7e` |
| E14 CIFAR-10/100-C severity curve | `notebooks/14_cifar_c/` | `393eb82` |
| E15 calibration control | `notebooks/15_calibration/` | `13caa11` |

Each experiment's commit is tagged (`e10-associative-memory` … `e15-calibration`; list them with `git tag -l 'e1*'`).
Detailed numbers are in each notebook's `insights.md`.

## Repository Layout

- `src/dememte/models/dememte.py` — `DeMemteVQSA`, `VQSAFusion`, and public factories.
- `src/dememte/models/vq.py` — spatial vector quantizer and VQ losses.
- `src/dememte/training.py` — strict VQSA training loop plus ResNet baseline training.
- `src/dememte/evaluation.py` — clean/corrupt evaluation plus VQSA diagnostics.
- `src/dememte/config.py` — default VQSA config and paper-style ablations.
- `notebooks/` — experiment notebooks.
- `archive/notebooks/` — legacy notebooks kept only as historical material.

## Training Objective

For training, DeMemte builds a mixed batch:

```text
x_mixed = concat(clean_images, corrupt(clean_images))
y_mixed = concat(labels, labels)
```

The optimized loss is:

```text
loss = cross_entropy(logits, y_mixed) + vq_weight * vq_loss
vq_loss = codebook_loss + commitment_cost * commitment_loss
```

The default `E5Config` uses:

- `latent_dim = 256`
- `num_embeddings = 1024`
- `quantizer_type = "vq"`
- `vqsa_heads = 4`
- `vqsa_layers = 2`
- `vqsa_dropout = 0.1`
- `commitment_cost = 0.25`
- `vq_weight = 1.0`
- `train_corrupt_prob = 0.7`

E6 adds anti-collapse quantizer variants:

- `e6_paper_faithful` — original gradient-updated VQ control.
- `e6_zq_align_mse` — original VQ plus clean/corrupt `zq` alignment.
- `e6_ema_kmeans_restart` — EMA codebook updates, k-means initialization, and dead-code restarts.
- `e6_winner` — stable alias for the best VQ codebook variant, currently EMA + k-means + dead-code restarts.
- `e6_simvq_linear` — SimVQ-style codebook from a learned global linear transform.
- `e6_fsq` — finite scalar quantization without a learned lookup table.

E7 adds online test-time adaptation over the E6 winner checkpoint:

- `source` — reloads `e6_ema_kmeans_restart` without adaptation.
- `tent_bn` — TENT-style entropy minimization over BatchNorm affine parameters only.
- `eata_lite_d005` / `eata_lite_d04` — EATA-style reliable and non-redundant sample filtering without Fisher regularization.

The TTA implementation keeps dropout and the EMA VQ codebook in eval mode, so adaptation only changes BN scale/shift parameters. SAR was reviewed as part of the E7 design, but is intentionally not implemented in v1 because its SAM two-step optimizer and recovery policy add extra compute and stability decisions beyond the first TTA comparison.

## Ablations

The ablation registry now follows the paper's module breakdown:

- `vqsa_full` — codebook + concat fusion + self-attention.
- `no_codebook` — no VQ codebook, classifier sees duplicated original descriptors.
- `replace` — use the quantized descriptor as a replacement.
- `add` — add original and quantized descriptors.
- `concat_no_sa` — concatenate original and quantized descriptors without self-attention.

## Evaluation Metrics

Evaluation keeps the clean/corrupt classification metrics:

- `clean_acc`
- `corrupt_acc_avg`
- per-corruption accuracy
- `ece`, `nll`, `brier`

It also reports VQSA diagnostics:

- `vq_loss`
- `codebook_loss`
- `commitment_loss`
- `dq_mean`
- `assignment_entropy`
- `codebook_perplexity`
- `hard_usage`
- `hard_perplexity`
- `dead_code_fraction`
- `attention_entropy`

Gate-specific metrics such as `gate_mean`, `gate_raw`, `pareidolia_rate`, and prediction-change metrics are intentionally removed.

## Checkpoint Compatibility

This migration intentionally breaks compatibility with legacy attractor/gate checkpoints. Public factories such as `make_dememte_e5()` and `make_dememte_variant()` now build `DeMemteVQSA`; old checkpoints should not be loaded into the new model.

## License

[CC BY-NC-SA 4.0](LICENSE): use and adapt with attribution, non-commercial only, derivatives under the same license.
