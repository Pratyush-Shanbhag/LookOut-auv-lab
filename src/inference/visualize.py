"""Visualization tools for trajectory predictions"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from typing import Optional, Tuple, List
import torch


def plot_bev_with_trajectories(
    lidar_bev: np.ndarray,
    radar_bev: np.ndarray,
    detections: Optional[np.ndarray] = None,
    pred_trajectories: Optional[np.ndarray] = None,
    gt_trajectory: Optional[np.ndarray] = None,
    save_path: Optional[Path] = None,
    title: str = "BEV with Trajectories",
    colors: Optional[List[str]] = None,
    bev_resolution: float = 0.5,
):
    """
    Plot BEV with detections and trajectory predictions
    
    Args:
        lidar_bev: LiDAR BEV grid (H, W)
        radar_bev: Radar BEV grid (H, W)
        detections: Optional detections (N, 5) [x, y, w, h, angle] in BEV coordinates
        pred_trajectories: Optional predicted trajectories (K, T, 2) in vessel-relative coordinates
        gt_trajectory: Optional ground truth trajectory (T, 2) in vessel-relative coordinates
        save_path: Optional path to save figure
        title: Plot title
        colors: Optional list of colors for K predictions
        bev_resolution: Meters per pixel
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    
    # Combine LiDAR and Radar for visualization
    combined_bev = np.maximum(lidar_bev, radar_bev * 0.5)  # Scale radar
    
    H, W = combined_bev.shape
    
    # Create extent for imshow (BEV coordinates)
    x_min = -H * bev_resolution / 2
    x_max = H * bev_resolution / 2
    y_min = -W * bev_resolution / 2
    y_max = W * bev_resolution / 2
    
    # Plot BEV
    ax.imshow(combined_bev, cmap='gray', origin='lower', alpha=0.7,
              extent=[y_min, y_max, x_min, x_max])
    
    # Plot detections
    if detections is not None:
        for det in detections:
            x, y, w, h, angle = det
            # Draw rotated bounding box
            rect = patches.Rectangle(
                (x - w/2, y - h/2),
                w, h,
                angle=np.degrees(angle),
                linewidth=2,
                edgecolor='red',
                facecolor='none',
            )
            ax.add_patch(rect)
            # Draw center point
            ax.plot(x, y, 'ro', markersize=8)
    
    # Plot ground truth trajectory
    if gt_trajectory is not None:
        # Convert from vessel-relative to BEV coordinates
        # Trajectories are in vessel-relative frame, need to transform to BEV
        if detections is not None and len(detections) > 0:
            center = detections[0][:2]
            vessel_angle = detections[0][4]
            
            # Rotate trajectory to BEV frame
            cos_a = np.cos(vessel_angle)
            sin_a = np.sin(vessel_angle)
            gt_rotated = gt_trajectory.copy()
            gt_rotated[:, 0] = gt_trajectory[:, 0] * cos_a - gt_trajectory[:, 1] * sin_a
            gt_rotated[:, 1] = gt_trajectory[:, 0] * sin_a + gt_trajectory[:, 1] * cos_a
            
            gt_abs = gt_rotated + center
        else:
            gt_abs = gt_trajectory
        
        ax.plot(gt_abs[:, 0], gt_abs[:, 1], 'g-', linewidth=3, label='Ground Truth', alpha=0.8)
        ax.plot(gt_abs[0, 0], gt_abs[0, 1], 'go', markersize=10, label='GT Start')
        ax.plot(gt_abs[-1, 0], gt_abs[-1, 1], 'gs', markersize=10, label='GT End')
    
    # Plot predicted trajectories
    if pred_trajectories is not None:
        if colors is None:
            colors = ['blue', 'cyan', 'magenta', 'yellow', 'orange']
        
        K = pred_trajectories.shape[0]
        for k in range(K):
            traj = pred_trajectories[k]
            
            # Convert from vessel-relative to BEV coordinates
            if detections is not None and len(detections) > 0:
                center = detections[0][:2]
                vessel_angle = detections[0][4]
                
                # Rotate trajectory to BEV frame
                cos_a = np.cos(vessel_angle)
                sin_a = np.sin(vessel_angle)
                traj_rotated = traj.copy()
                traj_rotated[:, 0] = traj[:, 0] * cos_a - traj[:, 1] * sin_a
                traj_rotated[:, 1] = traj[:, 0] * sin_a + traj[:, 1] * cos_a
                
                traj_abs = traj_rotated + center
            else:
                traj_abs = traj
            
            color = colors[k % len(colors)]
            ax.plot(traj_abs[:, 0], traj_abs[:, 1], '-', color=color, linewidth=2,
                   label=f'Prediction {k+1}', alpha=0.7)
            ax.plot(traj_abs[0, 0], traj_abs[0, 1], 'o', color=color, markersize=6)
            ax.plot(traj_abs[-1, 0], traj_abs[-1, 1], 's', color=color, markersize=6)
    
    ax.set_xlabel('X (meters)')
    ax.set_ylabel('Y (meters)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_trajectory_fan(
    pred_trajectories: np.ndarray,
    gt_trajectory: Optional[np.ndarray] = None,
    save_path: Optional[Path] = None,
    title: str = "Trajectory Fan",
):
    """
    Plot trajectory fan showing prediction uncertainty
    
    Args:
        pred_trajectories: Predicted trajectories (K, T, 2)
        gt_trajectory: Optional ground truth trajectory (T, 2)
        save_path: Optional path to save figure
        title: Plot title
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    
    K, T, _ = pred_trajectories.shape
    
    # Plot each prediction
    for k in range(K):
        traj = pred_trajectories[k]
        ax.plot(traj[:, 0], traj[:, 1], '-', alpha=0.5, linewidth=1.5)
    
    # Plot mean trajectory
    mean_traj = pred_trajectories.mean(axis=0)
    ax.plot(mean_traj[:, 0], mean_traj[:, 1], 'b-', linewidth=3, label='Mean Prediction')
    
    # Plot std envelope
    std_traj = pred_trajectories.std(axis=0)
    upper = mean_traj + std_traj
    lower = mean_traj - std_traj
    ax.fill_between(mean_traj[:, 0], lower[:, 1], upper[:, 1], alpha=0.2, color='blue')
    
    # Plot ground truth
    if gt_trajectory is not None:
        ax.plot(gt_trajectory[:, 0], gt_trajectory[:, 1], 'g-', linewidth=3, label='Ground Truth')
        ax.plot(gt_trajectory[0, 0], gt_trajectory[0, 1], 'go', markersize=10)
        ax.plot(gt_trajectory[-1, 0], gt_trajectory[-1, 1], 'gs', markersize=10)
    
    ax.set_xlabel('X (meters)')
    ax.set_ylabel('Y (meters)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def create_prediction_video(
    frames: List[dict],
    output_path: Path,
    fps: int = 12,
):
    """
    Create video from prediction frames
    
    Args:
        frames: List of frame dicts with 'bev', 'detections', 'predictions', 'gt'
        output_path: Path to save video
        fps: Frames per second
    """
    try:
        import cv2
    except ImportError:
        print("OpenCV not available, skipping video creation")
        return
    
    # Create temporary directory for frames
    temp_dir = output_path.parent / 'temp_frames'
    temp_dir.mkdir(exist_ok=True, parents=True)
    
    # Save frames
    frame_paths = []
    for i, frame in enumerate(frames):
        frame_path = temp_dir / f'frame_{i:06d}.png'
        
        # Create plot
        plot_bev_with_trajectories(
            frame['lidar_bev'],
            frame['radar_bev'],
            detections=frame.get('detections'),
            pred_trajectories=frame.get('predictions'),
            gt_trajectory=frame.get('gt'),
            save_path=frame_path,
            title=f"Frame {i}",
        )
        frame_paths.append(frame_path)
    
    # Create video
    if len(frame_paths) > 0:
        first_frame = cv2.imread(str(frame_paths[0]))
        height, width, _ = first_frame.shape
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        for frame_path in frame_paths:
            frame = cv2.imread(str(frame_path))
            out.write(frame)
        
        out.release()
    
    # Clean up
    import shutil
    shutil.rmtree(temp_dir)
    
    print(f"Video saved to {output_path}")

