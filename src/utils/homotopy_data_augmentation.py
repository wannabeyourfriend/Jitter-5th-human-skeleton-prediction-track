#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Homotopy-based Data Augmentation for Multi-Level Difficulty Datasets

This script implements advanced data augmentation using homotopy optimization
to create datasets with varying difficulty levels for progressive training.

Features:
1. Homotopy optimization for smooth pose transitions
2. Multi-level difficulty generation (Easy, Medium, Hard, Expert)
3. Curriculum learning support
4. Advanced motion interpolation
5. Anatomically-aware pose constraints
"""

import os
import sys
import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm
import random
from typing import List, Tuple, Dict, Optional
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R, Slerp
import json

# Add src directory to Python path
src_path = Path(__file__).parent.parent
sys.path.insert(0, str(src_path))

from dataset.asset import Asset

class HomotopyDataAugmenter:
    """
    Advanced data augmentation using homotopy optimization for multi-level difficulty
    """
    
    def __init__(self, data_root: str, track_dir: str, output_dir: str):
        self.data_root = data_root
        self.track_dir = track_dir
        self.output_dir = output_dir
        self.motion_data = []
        self.difficulty_levels = {
            'easy': {'angle_range': 15.0, 'complexity': 0.2},
            'medium': {'angle_range': 30.0, 'complexity': 0.5},
            'hard': {'angle_range': 45.0, 'complexity': 0.8},
            'expert': {'angle_range': 60.0, 'complexity': 1.0}
        }
        
        # Anatomical constraints for realistic poses
        self.joint_constraints = self._define_joint_constraints()
        
    def _define_joint_constraints(self) -> Dict:
        """
        Define anatomical constraints for different joint types
        """
        return {
            'spine': {'max_angle': 30.0, 'preferred_axis': [0, 1, 0]},
            'shoulder': {'max_angle': 180.0, 'preferred_axis': [1, 0, 0]},
            'elbow': {'max_angle': 150.0, 'preferred_axis': [0, 0, 1]},
            'hip': {'max_angle': 120.0, 'preferred_axis': [1, 0, 0]},
            'knee': {'max_angle': 150.0, 'preferred_axis': [0, 0, 1]},
            'finger': {'max_angle': 90.0, 'preferred_axis': [0, 0, 1]}
        }
    
    def load_motion_capture_data(self):
        """
        Load all motion capture data for homotopy interpolation
        """
        if not os.path.exists(self.track_dir):
            print(f"Warning: Track directory {self.track_dir} not found")
            return
            
        track_files = sorted([f for f in os.listdir(self.track_dir) if f.endswith('.npz')])
        print(f"Loading motion capture data from {len(track_files)} files")
        
        for track_file in tqdm(track_files, desc="Loading motion data"):
            track_path = os.path.join(self.track_dir, track_file)
            try:
                data = np.load(track_path)
                matrix_basis = data['matrix_basis']  # shape: (frame, J, 4, 4)
                
                # Sample frames to avoid memory issues
                num_frames = matrix_basis.shape[0]
                sample_indices = np.linspace(0, num_frames-1, min(50, num_frames), dtype=int)
                
                for idx in sample_indices:
                    self.motion_data.append(matrix_basis[idx])
                    
            except Exception as e:
                print(f"Error loading {track_file}: {e}")
                
        print(f"Loaded {len(self.motion_data)} motion frames")
    
    def homotopy_interpolation(self, pose_start: np.ndarray, pose_end: np.ndarray, 
                              num_steps: int = 10, smoothness_weight: float = 1.0) -> List[np.ndarray]:
        """
        Generate smooth pose interpolation using homotopy optimization
        
        Args:
            pose_start: Starting pose matrix_basis (J, 4, 4)
            pose_end: Ending pose matrix_basis (J, 4, 4)
            num_steps: Number of interpolation steps
            smoothness_weight: Weight for smoothness constraint
            
        Returns:
            List of interpolated poses
        """
        J = pose_start.shape[0]
        interpolated_poses = []
        
        # Convert rotation matrices to quaternions for smooth interpolation
        start_quats = []
        end_quats = []
        start_trans = []
        end_trans = []
        
        for j in range(J):
            # Extract rotation and translation
            start_rot = pose_start[j, :3, :3]
            end_rot = pose_end[j, :3, :3]
            start_trans.append(pose_start[j, :3, 3])
            end_trans.append(pose_end[j, :3, 3])
            
            # Convert to quaternions
            start_quats.append(R.from_matrix(start_rot).as_quat())
            end_quats.append(R.from_matrix(end_rot).as_quat())
        
        start_quats = np.array(start_quats)
        end_quats = np.array(end_quats)
        start_trans = np.array(start_trans)
        end_trans = np.array(end_trans)
        
        # Generate interpolation parameters
        t_values = np.linspace(0, 1, num_steps)
        
        for t in t_values:
            interpolated_pose = np.zeros((J, 4, 4))
            
            for j in range(J):
                # SLERP for rotations
                if np.dot(start_quats[j], end_quats[j]) < 0:
                    end_quats[j] = -end_quats[j]  # Choose shorter path
                
                # Smooth interpolation with homotopy-based weighting
                smooth_t = self._smooth_homotopy_weight(t, smoothness_weight)
                
                interp_quat = self._slerp_quaternion(start_quats[j], end_quats[j], smooth_t)
                interp_trans = start_trans[j] * (1 - smooth_t) + end_trans[j] * smooth_t
                
                # Convert back to matrix
                interpolated_pose[j, :3, :3] = R.from_quat(interp_quat).as_matrix()
                interpolated_pose[j, :3, 3] = interp_trans
                interpolated_pose[j, 3, 3] = 1.0
            
            interpolated_poses.append(interpolated_pose)
        
        return interpolated_poses
    
    def _smooth_homotopy_weight(self, t: float, smoothness: float) -> float:
        """
        Apply smooth homotopy weighting function
        """
        # Sigmoid-based smooth transition
        return 1 / (1 + np.exp(-smoothness * (t - 0.5) * 10))
    
    def _slerp_quaternion(self, q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
        """
        Spherical linear interpolation for quaternions
        """
        dot = np.dot(q1, q2)
        if dot < 0.0:
            q2 = -q2
            dot = -dot
        
        if dot > 0.9995:
            # Linear interpolation for very close quaternions
            result = q1 + t * (q2 - q1)
            return result / np.linalg.norm(result)
        
        theta_0 = np.arccos(np.abs(dot))
        sin_theta_0 = np.sin(theta_0)
        theta = theta_0 * t
        sin_theta = np.sin(theta)
        
        s0 = np.cos(theta) - dot * sin_theta / sin_theta_0
        s1 = sin_theta / sin_theta_0
        
        return s0 * q1 + s1 * q2
    
    def generate_difficulty_aware_poses(self, base_pose: np.ndarray, 
                                       difficulty: str, num_variations: int = 5) -> List[np.ndarray]:
        """
        Generate poses with specific difficulty level using anatomical constraints
        
        Args:
            base_pose: Base pose matrix_basis (J, 4, 4)
            difficulty: Difficulty level ('easy', 'medium', 'hard', 'expert')
            num_variations: Number of pose variations to generate
            
        Returns:
            List of generated poses
        """
        if difficulty not in self.difficulty_levels:
            raise ValueError(f"Unknown difficulty level: {difficulty}")
        
        config = self.difficulty_levels[difficulty]
        angle_range = config['angle_range']
        complexity = config['complexity']
        
        generated_poses = []
        
        for _ in range(num_variations):
            # Start with base pose
            new_pose = base_pose.copy()
            J = base_pose.shape[0]
            
            # Apply difficulty-based modifications
            for j in range(J):
                if np.random.random() < complexity:
                    # Generate random rotation within anatomical constraints
                    max_angle = np.radians(angle_range)
                    
                    # Random axis with anatomical bias
                    if j < 5:  # Spine joints
                        axis_bias = self.joint_constraints['spine']['preferred_axis']
                        max_angle = min(max_angle, np.radians(self.joint_constraints['spine']['max_angle']))
                    elif j < 15:  # Arm joints
                        axis_bias = self.joint_constraints['shoulder']['preferred_axis']
                        max_angle = min(max_angle, np.radians(self.joint_constraints['shoulder']['max_angle']))
                    else:  # Other joints
                        axis_bias = [1, 1, 1]
                    
                    # Generate constrained random rotation
                    random_axis = np.array(axis_bias) + 0.3 * (np.random.random(3) - 0.5)
                    random_axis = random_axis / np.linalg.norm(random_axis)
                    random_angle = (np.random.random() - 0.5) * 2 * max_angle
                    
                    # Apply rotation
                    rotation_matrix = R.from_rotvec(random_axis * random_angle).as_matrix()
                    new_pose[j, :3, :3] = new_pose[j, :3, :3] @ rotation_matrix
            
            generated_poses.append(new_pose)
        
        return generated_poses
    
    def create_curriculum_dataset(self, asset_files: List[str], 
                                 augmentations_per_level: int = 10) -> Dict:
        """
        Create a curriculum learning dataset with progressive difficulty
        
        Args:
            asset_files: List of asset file paths
            augmentations_per_level: Number of augmentations per difficulty level
            
        Returns:
            Dictionary containing dataset statistics
        """
        stats = {
            'original': 0,
            'easy': 0,
            'medium': 0,
            'hard': 0,
            'expert': 0,
            'homotopy_interpolated': 0
        }
        
        # Create output directories
        for level in self.difficulty_levels.keys():
            level_dir = os.path.join(self.output_dir, level)
            os.makedirs(level_dir, exist_ok=True)
        
        # Original data directory
        original_dir = os.path.join(self.output_dir, 'original')
        os.makedirs(original_dir, exist_ok=True)
        
        # Homotopy interpolated data directory
        homotopy_dir = os.path.join(self.output_dir, 'homotopy_interpolated')
        os.makedirs(homotopy_dir, exist_ok=True)
        
        print(f"Processing {len(asset_files)} assets for curriculum dataset creation")
        
        for asset_file in tqdm(asset_files, desc="Creating curriculum dataset"):
            try:
                # Load original asset
                asset_path = os.path.join(self.data_root, asset_file)
                asset = Asset.load(asset_path)
                
                # Save original
                original_path = os.path.join(original_dir, asset_file)
                os.makedirs(os.path.dirname(original_path), exist_ok=True)
                np.savez_compressed(original_path, **asset.__dict__)
                stats['original'] += 1
                
                # Generate difficulty-based augmentations
                for difficulty in self.difficulty_levels.keys():
                    difficulty_poses = self.generate_difficulty_aware_poses(
                        asset.get_random_matrix_basis(self.difficulty_levels[difficulty]['angle_range']),
                        difficulty,
                        augmentations_per_level
                    )
                    
                    for i, pose in enumerate(difficulty_poses):
                        # Apply pose to asset
                        augmented_asset = Asset.load(asset_path)  # Fresh copy
                        augmented_asset.apply_matrix_basis(pose)
                        
                        # Save augmented asset
                        base_name = os.path.splitext(asset_file)[0]
                        aug_filename = f"{base_name}_aug_{difficulty}_{i}.npz"
                        aug_path = os.path.join(self.output_dir, difficulty, aug_filename)
                        
                        os.makedirs(os.path.dirname(aug_path), exist_ok=True)
                        np.savez_compressed(aug_path, **augmented_asset.__dict__)
                        stats[difficulty] += 1
                
                # Generate homotopy interpolations if motion data available
                if len(self.motion_data) > 0:
                    # Select random motion frames for interpolation
                    num_interpolations = min(5, len(self.motion_data))
                    selected_motions = random.sample(self.motion_data, num_interpolations)
                    
                    base_pose = asset.get_random_matrix_basis(15.0)  # Mild base pose
                    
                    for i, target_motion in enumerate(selected_motions):
                        # Generate homotopy interpolation
                        interpolated_poses = self.homotopy_interpolation(
                            base_pose, target_motion, num_steps=8, smoothness_weight=1.5
                        )
                        
                        for j, interp_pose in enumerate(interpolated_poses[1:-1]):  # Skip start and end
                            augmented_asset = Asset.load(asset_path)
                            augmented_asset.apply_matrix_basis(interp_pose)
                            
                            base_name = os.path.splitext(asset_file)[0]
                            interp_filename = f"{base_name}_homotopy_{i}_{j}.npz"
                            interp_path = os.path.join(homotopy_dir, interp_filename)
                            
                            os.makedirs(os.path.dirname(interp_path), exist_ok=True)
                            np.savez_compressed(interp_path, **augmented_asset.__dict__)
                            stats['homotopy_interpolated'] += 1
                            
            except Exception as e:
                print(f"Error processing {asset_file}: {e}")
                continue
        
        return stats
    
    def generate_dataset_metadata(self, stats: Dict) -> None:
        """
        Generate metadata file for the curriculum dataset
        """
        metadata = {
            'dataset_type': 'curriculum_learning_with_homotopy',
            'difficulty_levels': list(self.difficulty_levels.keys()),
            'statistics': stats,
            'total_samples': sum(stats.values()),
            'augmentation_methods': [
                'difficulty_aware_pose_generation',
                'homotopy_interpolation',
                'anatomical_constraints',
                'motion_capture_integration'
            ],
            'joint_constraints': self.joint_constraints
        }
        
        metadata_path = os.path.join(self.output_dir, 'dataset_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Dataset metadata saved to {metadata_path}")

def get_asset_files(data_dir: str) -> List[str]:
    """
    Get all asset files from the data directory
    """
    asset_files = []
    
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.endswith('.npz'):
                rel_path = os.path.relpath(os.path.join(root, file), data_dir)
                asset_files.append(rel_path)
    
    return sorted(asset_files)

def main():
    parser = argparse.ArgumentParser(description='Homotopy-based Data Augmentation for Multi-Level Difficulty')
    parser.add_argument('--data_root', type=str, required=True,
                       help='Root directory containing training data')
    parser.add_argument('--track_dir', type=str, default='data/track',
                       help='Directory containing motion capture data')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for augmented dataset')
    parser.add_argument('--augmentations_per_level', type=int, default=10,
                       help='Number of augmentations per difficulty level')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Set random seed
    np.random.seed(args.seed)
    random.seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize augmenter
    augmenter = HomotopyDataAugmenter(args.data_root, args.track_dir, args.output_dir)
    
    # Load motion capture data
    augmenter.load_motion_capture_data()
    
    # Get asset files
    asset_files = get_asset_files(args.data_root)
    print(f"Found {len(asset_files)} asset files")
    
    if len(asset_files) == 0:
        print("No asset files found. Please check the data_root path.")
        return
    
    # Create curriculum dataset
    print("Creating curriculum dataset with homotopy optimization...")
    stats = augmenter.create_curriculum_dataset(asset_files, args.augmentations_per_level)
    
    # Generate metadata
    augmenter.generate_dataset_metadata(stats)
    
    # Print statistics
    print("\n=== Dataset Creation Complete ===")
    print(f"Output directory: {args.output_dir}")
    print("\nDataset Statistics:")
    for level, count in stats.items():
        print(f"  {level.capitalize()}: {count} samples")
    print(f"\nTotal samples: {sum(stats.values())}")
    
    print("\nDataset structure:")
    print(f"  {args.output_dir}/")
    print(f"  ├── original/          # Original training data")
    print(f"  ├── easy/              # Easy difficulty augmentations")
    print(f"  ├── medium/            # Medium difficulty augmentations")
    print(f"  ├── hard/              # Hard difficulty augmentations")
    print(f"  ├── expert/            # Expert difficulty augmentations")
    print(f"  ├── homotopy_interpolated/  # Homotopy interpolated poses")
    print(f"  └── dataset_metadata.json   # Dataset metadata")

if __name__ == '__main__':
    main()