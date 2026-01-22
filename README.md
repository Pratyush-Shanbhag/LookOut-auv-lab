# LookOut Marine Vessel Trajectory Prediction

Implementation of the LookOut (ICCV 2021) paper for marine vessel trajectory prediction, adapted for LiDAR + Radar input and single-vessel scenarios.

## Overview

This project implements a modified version of LookOut for predicting diverse future trajectories of marine vessels using:
- **Input**: LiDAR + Radar BEV (Bird's Eye View)
- **Architecture**: CNN backbone + Detection head + CVAE + Diverse Sampler
- **Output**: K=3 diverse 5-second future trajectories

## Project Structure

```
LookOut/
├── configs/              # Configuration files
├── src/
│   ├── data/            # Data loading and preprocessing
│   ├── models/          # Model architectures
│   ├── training/        # Training scripts
│   ├── utils/           # Utilities (geometry, metrics, visualization)
│   └── inference/       # Inference and visualization
├── scripts/             # Utility scripts
├── tests/               # Unit tests
└── data/                # Data and annotations
```

## Installation

1. Clone the repository:
```bash
cd /home/pratyush/ISyE_Research/auv_lab/LookOut
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Install package in development mode:
```bash
pip install -e .
```

## Data Format

### Input Data
- LiDAR point clouds: `.bin` files in KITTI format (x, y, z, intensity)
- Radar point clouds: `.bin` files
- Data location: `/home/pratyush/ISyE_Research/datasets/extracted/marine_philos/sequences/00/`

### Annotations
Annotations should be in JSON format:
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
    }
  }
}
```

Place annotations at: `data/annotations/launch_annotations.json`

## Usage

### Phase 1: Data Pipeline (Current)

The data pipeline is implemented and ready to use:

```python
from src.data import MarineTrajectoryDataset

# Create dataset
dataset = MarineTrajectoryDataset(
    data_root="/home/pratyush/ISyE_Research/datasets/extracted/marine_philos",
    annotation_path="data/annotations/launch_annotations.json",
    split="train",
    use_augmentation=True,
)

# Get a sample
sample = dataset[0]
bev = sample['bev']  # (2, 200, 200) tensor
trajectory = sample['trajectory']  # (10, 2) tensor
annotation = sample.get('annotation')  # Optional dict
```

### Preprocessing

The preprocessing modules can be used independently:

```python
from src.data import LidarProcessor, RadarProcessor, BEVAssembler

# Process LiDAR
lidar_proc = LidarProcessor(bev_resolution=0.5, bev_size=(200, 200))
lidar_bev = lidar_proc.process(lidar_file_path)

# Process Radar
radar_proc = RadarProcessor(bev_resolution=0.5, bev_size=(200, 200))
radar_bev = radar_proc.process(radar_file_path)

# Assemble
assembler = BEVAssembler()
bev = assembler.assemble(lidar_bev, radar_bev)  # (2, 200, 200)
```

### Phase 2: Backbone Architecture

The CNN backbone is implemented following the LookOut paper:

```python
from src.models import LookOutBackbone
import torch

# Create backbone
backbone = LookOutBackbone(
    lidar_channels=[32, 64, 128, 256],
    lidar_strides=[1, 2, 2, 2],
    lidar_layers=[2, 2, 3, 6],
    radar_channels=[16, 32, 64, 128],
    radar_strides=[1, 2, 2, 2],
    radar_layers=[2, 2, 3, 3],
    fusion_channels=256,
    fusion_layers=4,
    use_groupnorm=True,
    num_groups=32,
)

# Forward pass
bev = torch.randn(2, 2, 200, 200)  # (B, 2, H, W)
features = backbone(bev)  # (B, 256, H/4, W/4) - 4x downsampled
```

**Architecture Details:**
- **LiDAR Branch**: 4 residual blocks [32→64→128→256] with multi-resolution feature concatenation
- **Radar Branch**: 4 residual blocks [16→32→64→128] with multi-resolution feature concatenation
- **Fusion Header**: 4 conv layers (256 filters each) to fuse LiDAR + Radar features
- **Output**: 4x downsampled feature maps (200×200 → 50×50)
- **Normalization**: GroupNorm (better for small batches)

### Phase 3: Detection Head

The detection head implements anchor-based rotated bounding box detection:

```python
from src.models import LookOutBackbone, DetectionHead
from src.utils.geometry import generate_anchors

# Create model
backbone = LookOutBackbone()
detection_head = DetectionHead(in_channels=256, num_anchors=9, num_classes=1)

# Forward pass
bev = torch.randn(2, 2, 200, 200)
features = backbone(bev)  # (B, 256, 50, 50)
cls_logits, reg_deltas = detection_head(features)
```

**Features:**
- **Anchor-based detection**: 9 anchors per location (3 scales × 3 aspect ratios)
- **Loss functions**: Binary Cross-Entropy with hard negative mining, Smooth L1 for regression
- **Post-processing**: Rotated NMS with IoU threshold 0.1
- **Training**: Full training script with validation, early stopping, and checkpointing

**Training:**
```bash
python src/training/train_detection.py --config-dir configs --device cuda
```

### Phase 4: Actor Feature Extraction

The actor feature extractor processes detected vessels to create feature representations:

```python
from src.models import LookOutBackbone, ActorFeatureExtractor

# Create models
backbone = LookOutBackbone()
feature_extractor = ActorFeatureExtractor(
    feature_channels=256,
    roi_size=(7, 7),
    spatial_scale=0.25,  # 4x downsampling
    actor_cnn_channels=[256, 256],  # 2 conv layers
    local_feature_dim=256,
    global_feature_dim=3,
)

# Extract features
features = backbone(bev)  # (B, 256, 50, 50)
detections = ...  # (N, 5) [x, y, w, h, angle] in BEV coordinates
actor_features = feature_extractor(features, detections)  # (N, 259)
```

**Architecture:**
- **Rotated RoI Align**: Extracts 7×7 feature crops around detected vessels
- **Actor CNN**: 2 conv layers (256→256→256) with max pooling
- **Local Features**: 256-dim feature vector from RoI crop
- **Global Features**: 3-dim [x, y, heading] relative to ego vessel
- **Final Features**: 259-dim concatenation [local:256, global:3]

### Phase 5: CVAE Training

The CVAE model learns to predict future trajectories from actor features:

```python
from src.models import CVAE

# Create CVAE
cvae = CVAE(
    actor_feature_dim=259,
    trajectory_dim=20,  # 10 waypoints × 2D
    latent_dim=32,
    encoder_hidden_dim=256,
    encoder_layers=3,
    decoder_hidden_dim=256,
    decoder_layers=4,
)

# Training
actor_features = ...  # (N, 259)
trajectory = ...  # (N, 20) ground truth
pred_trajectory, mu, logvar = cvae(actor_features, trajectory=trajectory)

# Inference
pred_trajectory, _, _ = cvae(actor_features)  # Sample from prior
```

**Architecture:**
- **Encoder q_φ(Z|X, Y)**: Takes actor features (259-dim) + GT trajectory (20-dim)
  - SIM GNN: 3 layers, hidden_dim=256
  - Outputs: μ and logvar (32-dim latent code)
- **Decoder f_θ(X, Z)**: Takes actor features (259-dim) + latent code (32-dim)
  - SIM GNN: 4 layers, hidden_dim=256
  - Outputs: Predicted trajectory (20-dim)
- **Loss**: Huber reconstruction loss + β * KL divergence (β=0.1)

**Training:**
```bash
python src/training/train_cvae.py \
    --config-dir configs \
    --device cuda \
    --backbone-checkpoint checkpoints/checkpoint_best.pth \
    --detection-checkpoint checkpoints/checkpoint_best.pth
```

### Phase 6: Diverse Sampler

The diverse sampler generates K=3 diverse trajectory predictions:

```python
from src.models import DiverseSampler, CVAEDecoder

# Create diverse sampler
diverse_sampler = DiverseSampler(
    actor_feature_dim=259,
    latent_dim=32,
    k_samples=3,
    hidden_dim=64,
    num_layers=3,
)

# Sample K diverse latent codes
latent_codes, mu, logvar = diverse_sampler.sample(actor_features)  # (N, K, 32)

# Decode all K samples
pred_trajectories = decoder(actor_features, latent_codes)  # (N, K, 20)
```

**Architecture:**
- **Two GNNs (SIMs)**: One for means (b_η_k), one for covariances (A_η_k)
- **Shared Noise**: Z_k = b_k(X) + A_k(X) * ε where ε ~ N(0,I) is shared
- **K=3 Samples**: Generates 3 diverse latent codes in parallel
- **Loss**: Multi-objective with reconstruction + diversity + KL terms

**Training:**
```bash
python src/training/train_diverse.py \
    --config-dir configs \
    --device cuda \
    --cvae-checkpoint checkpoints/cvae_checkpoint_best.pth
```

### Phase 7: Evaluation & Visualization

The evaluation pipeline computes metrics and generates visualizations:

```python
from src.inference import LookOutPredictor
from src.utils.metrics import compute_all_metrics

# Create predictor
predictor = LookOutPredictor(
    backbone_checkpoint='checkpoints/checkpoint_best.pth',
    detection_checkpoint='checkpoints/checkpoint_best.pth',
    cvae_checkpoint='checkpoints/cvae_checkpoint_best.pth',
    diverse_sampler_checkpoint='checkpoints/diverse_sampler_checkpoint_best.pth',
)

# Predict
results = predictor.predict(bev, annotation)
pred_trajectories = results['predictions']  # (K, T, 2)

# Compute metrics
metrics = compute_all_metrics(pred_trajectories, gt_trajectory)
```

**Metrics:**
- **minADE**: Minimum Average Displacement Error (accuracy)
- **minFDE**: Minimum Final Displacement Error (accuracy)
- **meanSASD**: Mean Scene Average Self-Distance (diversity)

**Visualization:**
- BEV plots with detections and trajectories
- Trajectory fans showing prediction uncertainty
- Video generation from predictions

**Evaluation:**
```bash
python scripts/evaluate.py \
    --backbone-checkpoint checkpoints/checkpoint_best.pth \
    --detection-checkpoint checkpoints/checkpoint_best.pth \
    --cvae-checkpoint checkpoints/cvae_checkpoint_best.pth \
    --diverse-checkpoint checkpoints/diverse_sampler_checkpoint_best.pth \
    --split val \
    --visualize \
    --output-dir evaluation_results
```

## Configuration

Edit configuration files in `configs/`:
- `data.yaml`: Data paths and preprocessing parameters
- `model.yaml`: Architecture hyperparameters
- `training.yaml`: Training schedules and optimizers

## Development Status

- [x] Phase 1: Data Pipeline & Preprocessing
- [x] Phase 2: CNN Backbone Architecture
- [x] Phase 3: Detection Head
- [x] Phase 4: Actor Feature Extraction
- [x] Phase 5: CVAE Training
- [x] Phase 6: Diverse Sampler
- [x] Phase 7: Evaluation & Visualization

## References

- LookOut Paper: "LookOut: Diverse Multi-Future Prediction and Planning for Self-Driving" (ICCV 2021)
- Original dataset: ATG4D
- Adapted for: MIT AUV Lab Marine Perception Dataset

## License

[Add license information]

