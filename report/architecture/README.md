# Role 4: Neural Architecture Design, Parameter Verification & `tf.GradientTape`

This directory contains the architecture deliverables for the **AIE231 Retinal OCT Classifier**:

1. **Architecture Diagrams (`architecture_diagrams.jpg`)**: Visual breakdown of Model A (`SimpleCNN`, 110,276 params) and Models B & C (`ResNet-50` Frozen vs. Fine-Tuned `conv5_block3`).
2. **Hand-Computed Parameter Verification (`parameter_counts.md`, `parameter_counts.csv`, `parameter_counts.json`)**: Layer-by-layer hand calculations verified against Keras `model.summary()` for Baselines 2A/2B and Models A/B/C.
3. **Manual `tf.GradientTape` Step Verification (`gradient_tape_verification.png`, `gradient_tape_verification.json`)**: 15 manual `tf.GradientTape` updates on a real OCT training batch (`32 x 224 x 224 x 3`), demonstrating non-zero gradient flow across trainable tensors and monotonic evaluation loss reduction (`1.386074 -> 1.381126`).

## Neural Architecture Diagrams

![Architecture Diagrams](architecture_diagrams.jpg)

## Manual `tf.GradientTape` Loss Reduction & Gradient Flow

![Manual GradientTape Verification](gradient_tape_verification.png)

## Reproducing From Code

Run the verification script from the repository root:

```bash
python -m src.verify_architecture --output-dir report/architecture
```
