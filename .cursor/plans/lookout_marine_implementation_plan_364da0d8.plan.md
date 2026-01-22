---
name: LookOut Marine Implementation Plan
overview: Implement LookOut paper architecture for marine vessel trajectory prediction with CNN backbone, supporting manual annotations when ready. System will process LiDAR+Radar BEV, train detection head, extract actor features, and predict K=3 diverse 5-second trajectories using CVAE + Diverse Sampler.
todos: []
---

# LookOut Marine Vessel Trajectory Prediction Imp

lementation Plan

## Overview

This plan implements the LookOut (ICCV 2021) architecture for marine vessel trajectory prediction, adapted for:

- **Input**: LiDAR + Radar BEV (instead of LiDAR + HD Maps)
- **Detection**: Manual annotations (to be created)
- **Output**: K=3 diverse 5-second future trajectories
- **Architecture**: CNN backbone + Detection head + CVAE + Diverse Sampler

## Project Structure

```javascript
LookOut/
├── configs/
│   ├── data.yaml              # Data paths, preprocessing params
│   ├── model.yaml             # Architecture hyperparameters
│   ├── training.yaml           # Training schedules, optimizers
│   └── detection.yaml          # Detection head specific configs
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py          # PyTorch Dataset for BEV + annotations
│   │   ├── preprocessing.py   # LiDAR voxelization, Radar rasterization
│   │   ├── annotation_loader.py # Load/interpolate manual annotations
│   │   └── transforms.py       # Data augmentation
│   ├── models/
│   │   ├── __init__.py
│   │   ├── backbone.py         # CNN backbone (LiDAR + Radar branches)
│   │   ├── detection_head.py   # Anchor-based rotated bbox detector
│   │   ├── actor_cnn.py        # RoI pooling + feature extraction
│   │   ├── cvae.py             # Encoder/Decoder GNNs
│   │   ├── diverse_sampler.py  # Diverse latent sampler (K=3)
│   │   └── lookout.py          # Full LookOut model assembly
│   ├── training/
│   │   ├── __init__.py
│   │   ├── train_detection.py  # Phase 2: Detection training
│   │   ├── train_cvae.py       # Phase 5: CVAE training
│   │   ├── train_diverse.py    # Phase 6: Diverse sampler training
│   │   └── losses.py           # Detection, CVAE, diversity losses
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── geometry.py         # Rotated IoU, coordinate transforms
│   │   ├── visualization.py    # BEV plots, trajectory fans
│   │   └── metrics.py          # minADE, minFDE, meanSASD
│   └── inference/
│       ├── __init__.py
│       ├── predict.py          # Inference pipeline
│       └── visualize.py        # Generate videos/plots
├── scripts/
│   ├── preprocess_data.py      # Extract BEV from raw data
│   ├── generate_gt_trajectories.py # Create GT from annotations
│   └── evaluate.py             # Run evaluation metrics
├── tests/
│   ├── test_preprocessing.py
│   ├── test_models.py
│   └── test_geometry.py
├── requirements.txt
├── README.md
└── setup.py
```



## Implementation Phases

### Phase 1: Data Pipeline & Preprocessing

**Files**: `src/data/preprocessing.py`, `src/data/dataset.py`

- **LiDAR Processing**:
- Load point clouds from extracted sequences
- Filter water surface (z < threshold)
- Voxelize to BEV grid: 200×200, 0.5m resolution
- Encode height channels (max pooling over z-axis)
- Output: [H, W] tensor with voxel occupancy
- **Radar Processing**:
- Load radar point clouds
- Rasterize to same BEV grid (200×200, 0.5m)
- Encode intensity/range in channels
- Output: [H, W] tensor
- **BEV Assembly**:
- Stack LiDAR + Radar: [2, H, W]
- Normalize channels independently
- Handle temporal history (if needed for future phases)
- **Annotation Loader** (`src/data/annotation_loader.py`):
- Load JSON annotations: `{frame_id: {x, y, w, h, angle}}`
- Interpolate between keyframes:
    - Linear interpolation for (x, y, w, h)
    - SLERP for angle (spherical linear interpolation)
- Validate bounds (check within BEV grid)
- Convert to anchor-based format for detection head
- **Ground Truth Trajectories**:
- Extract future positions from annotations
- Apply Savitzky-Golay smoothing (window=5, poly=2)
- Sample at 2Hz: 10 waypoints over 5 seconds
- Convert to vessel-relative coordinates
- Store as [T, 2] arrays (x, y per waypoint)

### Phase 2: CNN Backbone Architecture

**Files**: `src/models/backbone.py`, `configs/model.yaml`Following paper implementation details:

- **LiDAR Branch**:
- 4 residual blocks: [32→64→128→256] filters
- Strides: [1, 2, 2, 2]
- Layers per block: [2, 2, 3, 6]
- GroupNorm (groups=32) instead of BatchNorm
- Multi-resolution feature concatenation
- **Radar Branch** (replaces HD Map branch):
- 4 residual blocks: [16→32→64→128] filters
- Strides: [1, 2, 2, 2]
- Layers per block: [2, 2, 3, 3]
- GroupNorm
- **Fusion Header**:
- 4 conv layers, 256 filters each
- Channel-wise concatenation of LiDAR + Radar features
- Output: [B, 256, H/4, W/4] feature maps (4x downsampled)

### Phase 3: Detection Head

**Files**: `src/models/detection_head.py`, `src/training/train_detection.py`

- **Architecture**:
- Anchor-based detector (inspired by PIXOR)
- 9 anchors: 3 scales × 3 aspect ratios
- Two conv heads:
    - Classification: [B, 9, H/4, W/4] → confidence scores
    - Regression: [B, 9*5, H/4, W/4] → [x, y, w, h, angle]
- Single class: "vessel"
- **Loss Function** (`src/training/losses.py`):
- Classification: Binary Cross-Entropy with hard negative mining
- Regression: Smooth L1 for (x, y, w, h), Huber for angle
- Focal loss option for class imbalance
- **Post-processing**:
- NMS with rotated IoU (threshold=0.1)
- Confidence thresholding (max F1 on validation)
- Filter detections outside BEV bounds
- **Training**:
- 30-40 epochs, lr=1e-3 (Adam)
- 80/20 train/val split (stratified by time)
- Data augmentation: random rotation (±5°), translation (±2m), scaling (0.9-1.1x)
- Early stopping on validation loss

### Phase 4: Actor Feature Extraction

**Files**: `src/models/actor_cnn.py`

- **Rotated RoI Align**:
- Extract 7×7 feature crops around detected vessel
- Rotate crop to align with vessel heading
- Use `torchvision.ops.roi_align` with rotation matrix
- Crop spans: 10m back, 70m front, 40m each side (scaled for marine)
- **Actor CNN**:
- 2 conv layers: 256→256→256
- Max pooling after each layer
- Output: 256-dim local feature vector
- **Global Features**:
- [x, y, heading] relative to ego vessel (Philos)
- Concatenate: [256-dim local, 3-dim global] = 259-dim actor representation

### Phase 5: CVAE Training

**Files**: `src/models/cvae.py`, `src/training/train_cvae.py`

- **Encoder q_φ(Z|X, Y)**:
- Input: Actor features (259-dim) + GT trajectory (20-dim)
- GNN (SIM): 3 layers, hidden_dim=256
- Output: μ, logvar for latent code (latent_dim=32 for single vessel)
- Graph: Single node (single vessel scenario)
- **Decoder f_θ(X, Z)**:
- Input: Actor features (259-dim) + latent code (32-dim)
- GNN (SIM): 4 layers, hidden_dim=256
- Output: Predicted trajectory (10 waypoints × 2D = 20-dim)
- **Training**:
- Loss: Huber(Y_pred, Y_gt) + β * KL(q(Z|X,Y) || N(0,I))
- β = 0.1 (from paper)
- 50 epochs, lr=1e-4, Adam optimizer
- Batch size: 32
- Freeze detection backbone during CVAE training

### Phase 6: Diverse Sampler

**Files**: `src/models/diverse_sampler.py`, `src/training/train_diverse.py`

- **Architecture**:
- Two GNNs (SIM): one for means μ_k, one for variances σ_k
- K=3 prediction heads per GNN
- Shared noise reparameterization: Z_k = μ_k(X) + σ_k(X) * ε
- Each outputs 32-dim latent per sample
- **Training** (freeze decoder from Phase 5):
- Multi-objective loss:
    - E_r: min_k L2(Y_k, Y_gt) [reconstruction]
    - E_d: -Σ_{i≠j} L2(Y_i, Y_j) [diversity]
    - KL: Σ_k KL(p(Z_k|X) || N(0,I)) [regularization]
- Total: E_r + E_d + β * KL (β=0.1)
- 40 epochs, lr=5e-5, Adam optimizer
- Batch size: 16 (smaller due to K=3 forward passes)

### Phase 7: Evaluation & Visualization

**Files**: `src/utils/metrics.py`, `src/inference/visualize.py`

- **Metrics**:
- minADE: minimum average displacement error across K samples
- minFDE: minimum final displacement error
- meanSASD: mean scene average self-distance (diversity metric)
- **Visualization**:
- BEV plots: LiDAR + Radar + detections + 3 colored predictions
- Trajectory fan: Show uncertainty spreading over time
- Video generation: Animate predictions across frames

## Annotation Format Specification

**File**: `data/annotations/launch_annotations.json`

```json
{
  "metadata": {
    "dataset": "philos_2020_11_06_stationary_passed_by_launch",
    "num_keyframes": 120,
    "total_frames": 1200,
    "fps": 12,
    "bev_resolution": 0.5,
    "bev_size": [200, 200]
  },
  "annotations": {
    "frame_0000": {
      "x": 50.0,
      "y": 30.0,
      "width": 5.0,
      "height": 2.0,
      "angle": 0.785
    },
    "frame_0120": { ... }
  }
}
```

**Interpolation Strategy**:

- Linear interpolation for (x, y, width, height)
- SLERP for angle: `angle(t) = slerp(angle_prev, angle_next, t)`
- Handle edge cases: missing frames, out-of-bounds

## Configuration Files

**`configs/data.yaml`**:

```yaml
data_root: /home/pratyush/ISyE_Research/datasets/extracted/marine_philos
annotations_path: data/annotations/launch_annotations.json
bev_resolution: 0.5  # meters per pixel
bev_size: [200, 200]  # H, W
lidar_height_threshold: -0.5  # Filter water surface
radar_intensity_scale: 1.0
train_val_split: 0.8
```

**`configs/model.yaml`**:

```yaml
backbone:
  lidar_channels: [32, 64, 128, 256]
  radar_channels: [16, 32, 64, 128]
  fusion_channels: 256
  use_groupnorm: true
  groupnorm_groups: 32

detection:
  num_anchors: 9
  anchor_scales: [1.0, 1.5, 2.0]
  anchor_ratios: [0.5, 1.0, 2.0]
  nms_iou_threshold: 0.1

actor_cnn:
  roi_size: [7, 7]
  output_dim: 256
  global_feature_dim: 3

cvae:
  latent_dim: 32
  encoder_layers: 3
  decoder_layers: 4
  hidden_dim: 256
  beta: 0.1

diverse_sampler:
  k_samples: 3
  latent_dim: 32
  beta: 0.1
```

**`configs/training.yaml`**:

```yaml
detection:
  epochs: 40
  lr: 1e-3
  batch_size: 16
  optimizer: adam
  weight_decay: 1e-4

cvae:
  epochs: 50
  lr: 1e-4
  batch_size: 32
  optimizer: adam
  beta: 0.1

diverse:
  epochs: 40
  lr: 5e-5
  batch_size: 16
  optimizer: adam
  beta: 0.1
```



## Development Workflow

1. **Phase 1-2**: Build data pipeline + backbone (can test without annotations using mock data)
2. **Create annotations**: Use annotation tool to label 120 keyframes
3. **Phase 3**: Train detection head with annotations
4. **Phase 4**: Extract actor features from detections
5. **Phase 5**: Train CVAE on actor features + GT trajectories
6. **Phase 6**: Train diverse sampler
7. **Phase 7**: Evaluate and visualize

## Key Implementation Details

- **GNN (SIM)**: Scene Interaction Module from paper
- Graph: Single node for single vessel (can extend to multi-vessel later)
- Edge features: Distance between actors (not needed for single vessel)
- 3-layer MLP for edge activation, GRU for node update, 2-layer MLP for output
- **Coordinate Systems**:
- BEV: Ego-centric (Philos at center)
- Trajectories: Vessel-relative (centered at vessel, aligned with heading)
- **Memory Optimization**:
- Use gradient checkpointing for large models
- Mixed precision training (FP16) if supported
- DataLoader with num_workers > 0

## Dependencies

See `requirements.txt` for full list. Key packages:

- PyTorch >= 1.10.0
- torchvision >= 0.11.0
- numpy >= 1.21.0