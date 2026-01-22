I'm implementing a modified version of the LookOut paper for marine vessel trajectory prediction WITH manual annotations and WITH the CNN backbone architecture from the paper.

CONTEXT:
- Paper: LookOut (ICCV 2021) - diverse multi-future prediction for self-driving
  * paper contents found at `/home/pratyush/ISyE_Research/auv_lab/LookOut/context/paper_contents/`
- Original dataset: ATG4D (urban driving with HD maps, multiple actors)
- My dataset: MIT AUV Lab Marine Perception - philos_2020_11_06_stationary_passed_by_launch
  * Found at `/home/pratyush/ISyE_Research/datasets/unzipped/auv_lab/philos_2020_11_06_stationary_passed_by_launch`
  * Refer to `/home/pratyush/ISyE_Research/auv_lab/LookOut/context/implementation_context/dataset_metadata.md` for dataset metadata information
  * LiDAR and Radar data have already been extracted in `/home/pratyush/ISyE_Research/datasets/extracted/marine_philos/`
- Key modifications: 
  * Using LiDAR + Radar instead of LiDAR + HD Maps
  * K=3 diverse samples instead of K=15 (faster training/inference)
  * Manual annotations provided (120 keyframes with oriented bounding boxes)
  * Single vessel scenario (simplified from multi-agent)

DATASET SPECIFICS:
- Duration: ~100 seconds (1,200 frames at 12 fps)
- Sensors: Velodyne LiDAR, Marine Radar, 3 cameras, 2 thermal cameras, IMU, GPS
- Single actor: One launch (small vessel) passing stationary vessel (Philos)
- ROS bag format with topics for each sensor
- Manual annotations: 120 keyframes annotated with oriented bounding boxes
  * Format: JSON with frame_id and bbox [x, y, width, height, angle]
  * Interpolated to all 1,200 frames for complete coverage
  * Annotation file path: `/home/pratyush/ISyE_Research/datasets/extracted/marine_philos/annotations/launch_annotations.json`
  * Annotations will be created in parallel with initial development

PROJECT GOAL:
Build a PyTorch implementation that:
1. Uses CNN backbone (as in paper) to process LiDAR + Radar BEV
2. Trains object detector using manual annotations (to be provided)
3. Extracts actor features via RoI pooling (as in paper)
4. Trains CVAE + Diverse Sampler to predict 3 diverse 5-second future trajectories
5. Follows LookOut architecture closely while adapting to marine domain

ARCHITECTURAL APPROACH:

✅ KEEP FROM PAPER (Main Architecture):
- CNN Backbone: Processes voxelized LiDAR + rasterized Radar (BEV)
- Object Detector: Rotated bounding box detection head
- Actor CNN: RoI pooling + feature extraction around each actor
- CVAE: Encoder + Decoder with GNN for motion forecasting
- Diverse Sampler: Shared noise reparameterization for K diverse latents
- Multi-objective training: reconstruction + diversity + KL

🔄 MODIFICATIONS:

Input Processing:
- Replace HD map with Radar rasterization in BEV
- Input: [B, 2, H, W] where channel 0 = LiDAR voxels, channel 1 = Radar returns
- Same voxelization approach as paper but filter water surface

Detection (Supervised with Manual Annotations):
- Use manual annotations for training
- Load annotations from JSON file
- Interpolate between keyframes for full coverage
- Single class: "vessel" instead of vehicle/pedestrian/cyclist
- Standard supervised detection training

Actor Features:
- Same rotated RoI align as paper
- Same Actor CNN architecture
- Global features: [x, y, heading] relative to ego vessel

Prediction:
- K=3 diverse samples (instead of 15) for faster training
- Same CVAE architecture (GNN-based encoder/decoder)
- Same Diverse Sampler architecture (pair of GNNs)
- 5-second horizon at 2Hz (10 waypoints × 2D = 20-dim output)

❌ SKIP (Not needed for single vessel):
- Planning module (ego is stationary)
- Planning diversity energy (no downstream planner)
- Scenario probability scorer (insufficient diversity in single vessel)
- Multi-actor interaction modeling (only 1 actor)

IMPLEMENTATION PHASES:

Phase 1: Data Pipeline & Manual Annotations
- ROS bag reader: Extract and synchronize LiDAR + Radar
- Preprocess LiDAR: Filter water surface, voxelize to BEV grid (200×200, 0.5m res)
- Preprocess Radar: Rasterize returns to BEV grid (same resolution)
- Annotation loader:
  * Load manual annotations from JSON (data/annotations/launch_annotations.json)
  * Interpolate between keyframes (linear for position, SLERP for angle)
  * Validate annotations (check bounds, detect outliers)
  * Convert to training format compatible with detection head
- Ground truth trajectory generation:
  * Use annotated vessel positions across frames
  * Apply Savitzky-Golay smoothing
  * Extract 5-second future windows (10 waypoints at 2Hz)
  * Convert to vessel-relative coordinates

Phase 2: CNN Backbone & Detection (Following Paper Section 3.1)
- Backbone CNN:
  * Input: [B, 2, H, W] (LiDAR + Radar BEV)
  * Architecture: 4 residual blocks [64→128→128→256→256]
  * Output: [B, 256, H/4, W/4] feature maps
  * Use GroupNorm (better for small batches)
  
- Detection Head:
  * Anchor-based oriented bounding box detector
  * 9 anchors: 3 scales × 3 aspect ratios
  * Output: [x, y, w, h, angle, confidence]
  * Loss: BCE (classification) + Smooth L1 (regression + angle)
  * NMS with rotated IoU post-processing
  
- Training strategy:
  * Train on manual annotations for 30-40 epochs
  * 80/20 train/val split (stratified by time)
  * Evaluate on validation set every 5 epochs
  * Early stopping based on validation loss
  * Data augmentation: random rotation, translation, scaling

Phase 3: Actor Feature Extraction (Following Paper)
- Rotated RoI Align:
  * Extract 7×7 feature crops around detected vessel
  * Rotate crop to align with vessel heading
  * Use torchvision.ops.roi_align with rotation
  
- Actor CNN:
  * 2 conv layers: 256→256→256 with max pooling
  * Output: 256-dim local feature vector
  
- Concatenate global features:
  * [x_local (256-dim), x_global (3-dim: x, y, heading)]
  * Final actor representation: 259-dim vector

Phase 4: Trajectory Ground Truth Generation
- Use tracking results from Phase 1
- For each frame t with detected vessel:
  * Extract future trajectory: positions at t+Δt for next 5 seconds
  * Sample at 2Hz: 10 waypoints
  * Convert to vessel-relative coordinates
  * Apply Savitzky-Golay smoothing
  * Store as training label

Phase 5: CVAE Training (Following Paper Section 3.1, Eq. 2)
- Encoder q_φ(Z|X,Y):
  * Input: Actor features (259-dim) + GT trajectory (20-dim)
  * GNN: 3 layers, hidden_dim=256
  * Output: μ and logvar for latent code (latent_dim=32)
  
- Decoder f_θ(X,Z):
  * Input: Actor features (259-dim) + latent code (32-dim)
  * GNN: 4 layers, hidden_dim=256
  * Output: Predicted trajectory (10 waypoints × 2D = 20-dim)
  
- Training:
  * Loss: Huber(Y_pred, Y_gt) + β * KL(q(Z|X,Y) || p(Z))
  * β = 0.1 (from paper)
  * 50 epochs, lr=1e-4, Adam optimizer
  * Batch size: 32

Phase 6: Diverse Sampler (Following Paper Section 3.2, Eq. 3-9)
- Architecture:
  * Two GNNs: one for means, one for variances
  * K=3 prediction heads per GNN
  * Shared noise reparameterization: Z_k = μ_k(X) + σ_k(X) * ε
  
- Training (freeze decoder from Phase 5):
  * Multi-objective loss:
    - E_r: min_k L2(Y_k, Y_gt) [reconstruction]
    - E_d: -Σ_{i≠j} L2(Y_i, Y_j) [diversity]
    - KL: Σ_k KL(p(Z_k|X) || N(0,I)) [regularization]
  * Total: E_r + E_d + β * KL (β=0.1)
  * 40 epochs, lr=5e-5, Adam optimizer
  * Batch size: 16 (smaller due to K forward passes)

Phase 7: Evaluation & Visualization
- Metrics (from paper Section 4.1):
  * minADE: minimum average displacement error
  * minFDE: minimum final displacement error
  * meanSASD: mean scene average self-distance (diversity)
  
- Visualization:
  * BEV plots: LiDAR + Radar + detections + 5 colored predictions
  * Trajectory fan: Show prediction uncertainty spreading over time
  * Video generation: Animate predictions across frames

EXPECTED OUTPUT:
Given LiDAR + Radar BEV → 5 diverse predicted trajectories
- Uses CNN backbone for robust feature extraction
- Supervised detection with clean manual labels
- Demonstrates core LookOut diverse sampling innovation
- Professional architecture following published paper

WHY USE CNN WITH MANUAL ANNOTATIONS:
1. **Robust features:** CNN extracts spatial patterns (vessel shape, context)
2. **Scalability:** Architecture ready for multi-vessel scenarios
3. **Transfer learning:** Can pretrain on other datasets if needed
4. **Paper fidelity:** Closer to original LookOut implementation
5. **Better performance:** CNN features > hand-crafted features
6. **End-to-end:** Everything differentiable and jointly optimizable
7. **Clean labels:** Manual annotations ensure high-quality detector training

DELIVERABLES:
1. Complete project structure matching paper architecture
2. Annotation interpolation and validation pipeline
3. CNN backbone + detection training code
4. CVAE training (Stage 1)
5. Diverse Sampler training (Stage 2)
6. Inference pipeline with visualization
7. Evaluation metrics
8. Config files with paper hyperparameters
9. README with detailed instructions
10. Annotation tool (optional, for additional datasets)

TECHNICAL STACK:
- Python 3.8+, PyTorch 1.10+
- ROS/rosbag for data loading (data already extracted)
- scipy (Savitzky-Golay smoothing, interpolation)
- torchvision (RoI operations)
- matplotlib, OpenCV (visualization)
- Optional: CVAT or custom annotation tool

ADVANTAGES OF THIS APPROACH:
✅ Follows paper architecture closely
✅ Clean manual annotations → faster convergence & better accuracy
✅ No iterative pseudo-label refinement needed
✅ Best detection accuracy possible
✅ Simpler training pipeline (single pass, no bootstrapping)
✅ Produces robust learned features
✅ Publishable implementation
✅ Annotations only take 30-60 minutes (minimal time investment)

Please create:
1. Detailed project directory structure
2. List of all Python modules with responsibilities
3. requirements.txt with specific versions
4. Step-by-step development workflow optimized for parallel annotation
5. Config file templates with paper hyperparameters
6. Annotation format specification and interpolation strategy