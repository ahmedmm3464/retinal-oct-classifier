# Hand-Computed Parameter Counts vs `model.summary()` Verification

Formulas used (AIE231 Project Specification Section 3.4):
- `Dense = inputs * units + units`
- `Conv2D = (F * F * C_in + 1) * filters`
- `BatchNormalization = 4 * channels` (`2 * channels` trainable + `2 * channels` non-trainable)

## Baseline 2A: Softmax Logistic Regression (64x64x3)
- **Input Shape:** `(64, 64, 3)`
- **Total Parameters:** `49,156` (Keras `summary()`: `49,156` — **Exact Match**)
- **Trainable Parameters:** `49,156` | **Non-Trainable:** `0`

| Layer | Type | Output Shape | Hand Formula | Hand Params | Keras Params | Justification |
|---|---|---|---|---:|---:|---|
| `flatten` | Flatten | `(None, 12288)` | `0 (reshapes spatial tensor only)` | 0 | 0 | Flattens downscaled 3-channel OCT intensities into a 1D feature vector for linear classification. |
| `dense` | Dense (Softmax + L2=1e-4) | `(None, 4)` | `12288 * 4 + 4` | 49,156 | 49,156 | 4-unit Softmax output paired with Categorical Cross-Entropy produces calibrated probabilities across the 4 mutually exclusive retinal classes. |

## Baseline 2B: Single-Hidden-Layer MLP
- **Input Shape:** `(224, 224, 3)`
- **Total Parameters:** `1,573,508` (Keras `summary()`: `1,573,508` — **Exact Match**)
- **Trainable Parameters:** `1,573,508` | **Non-Trainable:** `0`

| Layer | Type | Output Shape | Hand Formula | Hand Params | Keras Params | Justification |
|---|---|---|---|---:|---:|---|
| `input_layer` | InputLayer | `(None, 224, 224, 3)` | `0` | 0 | 0 | Unified 224x224x3 input interface shared with all CNN architectures. |
| `resizing` | Resizing(64, 64) | `(None, 64, 64, 3)` | `0` | 0 | 0 | Downsamples spatial resolution before flattening so the dense layer stays tractable and less prone to pixel-level memorization. |
| `flatten` | Flatten | `(None, 12288)` | `0` | 0 | 0 | Converts 2D image grid into a 12,288-element vector. |
| `dense` | Dense(128, ReLU) | `(None, 128)` | `12288 * 128 + 128` | 1,572,992 | 1,572,992 | 128 ReLU units introduce non-linear feature combinations without vanishing positive gradients. |
| `dropout` | Dropout(0.3) | `(None, 128)` | `0` | 0 | 0 | Randomly zeroes 30% of hidden activations during training to prevent co-adaptation on the 1.57M dense weights. |
| `dense_1` | Dense(4, Softmax) | `(None, 4)` | `128 * 4 + 4` | 516 | 516 | 4-class Softmax head trained with Categorical Cross-Entropy for multi-class retinal triage. |

## Model A: Custom SimpleCNN (filters=[32, 64, 128])
- **Input Shape:** `(224, 224, 3)`
- **Total Parameters:** `110,276` (Keras `summary()`: `110,276` — **Exact Match**)
- **Trainable Parameters:** `110,276` | **Non-Trainable:** `0`

| Layer | Type | Output Shape | Hand Formula | Hand Params | Keras Params | Justification |
|---|---|---|---|---:|---:|---|
| `conv2d` | Conv2D(32, 3x3, same, ReLU) | `(None, 224, 224, 32)` | `(3 * 3 * 3 + 1) * 32` | 896 | 896 | 3x3 kernels with 'same' padding preserve retinal boundary geometry while capturing local layer edges and speckle textures; ReLU avoids saturation. |
| `max_pooling2d` | MaxPooling2D(2x2) | `(None, 112, 112, 32)` | `0` | 0 | 0 | Halves spatial dimensions (224->112) to expand receptive field and provide local translation invariance. |
| `conv2d_1` | Conv2D(64, 3x3, same, ReLU) | `(None, 112, 112, 64)` | `(3 * 3 * 32 + 1) * 64` | 18,496 | 18,496 | Doubling filters to 64 compensates for spatial downsampling and detects mid-level retinal layer deformations and fluid pockets. |
| `max_pooling2d_1` | MaxPooling2D(2x2) | `(None, 56, 56, 64)` | `0` | 0 | 0 | Reduces feature map to 56x56 while retaining strongest pathological responses (hyper-reflective drusen / subretinal fluid). |
| `conv2d_2` | Conv2D(128, 3x3, same, ReLU) | `(None, 56, 56, 128)` | `(3 * 3 * 64 + 1) * 128` | 73,856 | 73,856 | 128 filters extract higher-level structural patterns distinguishing CNV neovascular membranes from DME cystoid spaces and Drusen bumps. |
| `max_pooling2d_2` | MaxPooling2D(2x2) | `(None, 28, 28, 128)` | `0` | 0 | 0 | Compresses spatial map to 28x28 prior to global aggregation. |
| `global_average_pooling2d` | GlobalAveragePooling2D | `(None, 128)` | `0` | 0 | 0 | Aggregates each 28x28 map into 1 mean descriptor (128 values instead of 100,352 via Flatten), slashing parameters and overfitting. |
| `dense` | Dense(128, ReLU) | `(None, 128)` | `128 * 128 + 128` | 16,512 | 16,512 | 128-unit ReLU bottleneck combines global convolutional descriptors into discriminative class embeddings. |
| `dropout` | Dropout(0.3) | `(None, 128)` | `0` | 0 | 0 | Dropout (p=0.3) combined with EarlyStopping on val_loss regularizes the classifier head against overfitting majority CNV/NORMAL scans. |
| `dense_1` | Dense(4, Softmax) | `(None, 4)` | `128 * 4 + 4` | 516 | 516 | 4-unit Softmax output with Categorical Cross-Entropy matches mutually exclusive one-hot OCT labels. |

## Model B: Frozen Pretrained ResNet-50 + Custom Head
- **Input Shape:** `(224, 224, 3)`
- **Total Parameters:** `24,113,284` (Keras `summary()`: `24,113,284` — **Exact Match**)
- **Trainable Parameters:** `525,572` | **Non-Trainable:** `23,587,712`

| Layer | Type | Output Shape | Hand Formula | Hand Params | Keras Params | Justification |
|---|---|---|---|---:|---:|---|
| `input_layer_1` | InputLayer | `(None, 224, 224, 3)` | `0` | 0 | 0 | 224x224x3 input scaled with ResNet-50 caffe zero-centered BGR preprocessing to match ImageNet pretraining statistics. |
| `resnet50` | ResNet50(include_top=False, trainable=False) | `(None, 7, 7, 2048)` | `Pretrained 50-layer residual backbone (all 175 layers frozen)` | 23,587,712 | 23,587,712 | Reuses generic ImageNet edge/texture/shape filters with training=False so BatchNorm running statistics stay stable while the new head warms up. |
| `global_average_pooling2d` | GlobalAveragePooling2D | `(None, 2048)` | `0` | 0 | 0 | Pools 7x7x2048 spatial maps into a 2048-D feature vector, avoiding a 100,352-input Flatten explosion. |
| `dense` | Dense(256, ReLU) | `(None, 256)` | `2048 * 256 + 256` | 524,544 | 524,544 | 256 ReLU units project generic 2048-D ImageNet features into a domain-specific retinal triage subspace. |
| `dropout` | Dropout(0.3) | `(None, 256)` | `0` | 0 | 0 | Dropout (0.3) + EarlyStopping regularizes the 524,544-parameter projection layer. |
| `dense_1` | Dense(4, Softmax) | `(None, 4)` | `256 * 4 + 4` | 1,028 | 1,028 | 4-unit float32 Softmax output trained with class-weighted Categorical Cross-Entropy. |

## Model C: Fine-Tuned ResNet-50 (conv5_block3 Unfrozen, unfreeze_layers=10)
- **Input Shape:** `(224, 224, 3)`
- **Total Parameters:** `24,113,284` (Keras `summary()`: `24,113,284` — **Exact Match**)
- **Trainable Parameters:** `4,991,236` | **Non-Trainable:** `19,122,048`

| Layer | Type | Output Shape | Hand Formula | Hand Params | Keras Params | Justification |
|---|---|---|---|---:|---:|---|
| `input_layer_1` | InputLayer | `(None, 224, 224, 3)` | `0` | 0 | 0 | 224x224x3 ResNet-50 preprocessed OCT tensor. |
| `resnet50` | ResNet50(unfreeze_layers=10) | `(None, 7, 7, 2048)` | `Frozen [conv1..conv5_block2]=19,115,904 + Unfrozen conv5_block3=[(1*1*2048+1)*512 + 4*512 + (3*3*512+1)*512 + 4*512 + (1*1*512+1)*2048 + 4*2048]` | 23,587,712 | 23,587,712 | Unfreezes only the final residual bottleneck (conv5_block3) with a small learning rate (5e-5) to adapt high-level semantic filters to grayscale OCT speckle textures while preserving low-level edge detectors. |
| `global_average_pooling2d` | GlobalAveragePooling2D | `(None, 2048)` | `0` | 0 | 0 | Spatial average pooling over 7x7 feature maps. |
| `dense` | Dense(256, ReLU) | `(None, 256)` | `2048 * 256 + 256` | 524,544 | 524,544 | 256-unit ReLU classification head co-adapted with conv5_block3. |
| `dropout` | Dropout(0.3) | `(None, 256)` | `0` | 0 | 0 | Dropout (0.3) + EarlyStopping prevents overfitting the 4.99M trainable weights. |
| `dense_1` | Dense(4, Softmax) | `(None, 4)` | `256 * 4 + 4` | 1,028 | 1,028 | 4-class Softmax output layer with Categorical Cross-Entropy loss. |

### Hand Breakdown of Unfrozen `conv5_block3` (Last 10 Layers of ResNet-50)
| Sublayer | Formula | Total Params | Trainable Params |
|---|---|---:|---:|
| `conv5_block3_1_conv (1x1)` | `(1*1*2048 + 1)*512` | 1,049,088 | 1,049,088 |
| `conv5_block3_1_bn` | `4*512 (2*512 trainable)` | 2,048 | 1,024 |
| `conv5_block3_2_conv (3x3)` | `(3*3*512 + 1)*512` | 2,359,808 | 2,359,808 |
| `conv5_block3_2_bn` | `4*512 (2*512 trainable)` | 2,048 | 1,024 |
| `conv5_block3_3_conv (1x1)` | `(1*1*512 + 1)*2048` | 1,050,624 | 1,050,624 |
| `conv5_block3_3_bn` | `4*2048 (2*2048 trainable)` | 8,192 | 4,096 |
