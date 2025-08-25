import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import os
from dataset.asset import Asset

class DifficultyLevel(Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    EXTREME = "extreme"

@dataclass
class AugmentationConfig:
    """
    Configuration for data augmentation parameters.
    """
    # Random pose parameters
    random_pose_angle: float = 30.0
    random_pose_probability: float = 0.5
    
    # Motion capture augmentation
    use_mocap_data: bool = True
    mocap_probability: float = 0.3
    mocap_data_dir: str = "data/track"
    
    # Noise augmentation
    vertex_noise_std: float = 0.001
    joint_noise_std: float = 0.001
    
    # Scaling augmentation
    scale_range: Tuple[float, float] = (0.9, 1.1)
    
    # Rotation augmentation
    rotation_angle_range: float = 15.0  # degrees
    
    # Difficulty-specific multipliers
    difficulty_multipliers: Dict[DifficultyLevel, float] = None
    
    def __post_init__(self):
        if self.difficulty_multipliers is None:
            self.difficulty_multipliers = {
                DifficultyLevel.EASY: 0.5,
                DifficultyLevel.MEDIUM: 1.0,
                DifficultyLevel.HARD: 1.5,
                DifficultyLevel.EXTREME: 2.0
            }

class DataAugmentationPipeline:
    """
    Comprehensive data augmentation pipeline with multiple difficulty levels.
    """
    
    def __init__(self, config: AugmentationConfig = None):
        self.config = config or AugmentationConfig()
        self.mocap_data = self._load_mocap_data()
        
    def _load_mocap_data(self) -> List[np.ndarray]:
        """
        Load motion capture data for augmentation.
        """
        mocap_data = []
        mocap_dir = self.config.mocap_data_dir
        
        if not os.path.exists(mocap_dir):
            print(f"Warning: Motion capture directory {mocap_dir} not found")
            return mocap_data
        
        try:
            for file in os.listdir(mocap_dir):
                if file.endswith('.npz'):
                    file_path = os.path.join(mocap_dir, file)
                    data = np.load(file_path)
                    if 'matrix_basis' in data:
                        matrix_basis = data['matrix_basis']
                        # Take random frames from the sequence
                        if len(matrix_basis.shape) > 3:  # (frame, J, 4, 4)
                            for frame_idx in range(0, matrix_basis.shape[0], 5):  # Every 5th frame
                                mocap_data.append(matrix_basis[frame_idx])
                        else:
                            mocap_data.append(matrix_basis)
            
            print(f"Loaded {len(mocap_data)} motion capture poses")
        except Exception as e:
            print(f"Error loading motion capture data: {e}")
        
        return mocap_data
    
    def apply_random_pose(self, asset: Asset, difficulty: DifficultyLevel) -> Asset:
        """
        Apply random pose augmentation.
        """
        multiplier = self.config.difficulty_multipliers[difficulty]
        angle = self.config.random_pose_angle * multiplier
        
        if np.random.rand() < self.config.random_pose_probability:
            matrix_basis = asset.get_random_matrix_basis(angle)
            asset.apply_matrix_basis(matrix_basis)
        
        return asset
    
    def apply_mocap_pose(self, asset: Asset, difficulty: DifficultyLevel) -> Asset:
        """
        Apply motion capture pose augmentation.
        """
        if not self.mocap_data or not self.config.use_mocap_data:
            return asset
        
        if np.random.rand() < self.config.mocap_probability:
            # Select random mocap pose
            mocap_pose = np.random.choice(self.mocap_data)
            
            # Adjust intensity based on difficulty
            multiplier = self.config.difficulty_multipliers[difficulty]
            if multiplier != 1.0:
                # Scale the rotation angles
                from scipy.spatial.transform import Rotation as R
                for i in range(mocap_pose.shape[0]):
                    if np.allclose(mocap_pose[i], np.eye(4)):
                        continue
                    
                    # Extract rotation part
                    rot_matrix = mocap_pose[i, :3, :3]
                    translation = mocap_pose[i, :3, 3]
                    
                    # Convert to axis-angle, scale, and convert back
                    try:
                        r = R.from_matrix(rot_matrix)
                        rotvec = r.as_rotvec()
                        scaled_rotvec = rotvec * multiplier
                        scaled_rot = R.from_rotvec(scaled_rotvec)
                        
                        mocap_pose[i, :3, :3] = scaled_rot.as_matrix()
                        mocap_pose[i, :3, 3] = translation
                    except Exception:
                        # If conversion fails, use original
                        pass
            
            asset.apply_matrix_basis(mocap_pose)
        
        return asset
    
    def apply_noise_augmentation(self, asset: Asset, difficulty: DifficultyLevel) -> Asset:
        """
        Apply noise to vertices and joints.
        """
        multiplier = self.config.difficulty_multipliers[difficulty]
        
        # Add noise to vertices
        vertex_noise = np.random.normal(0, self.config.vertex_noise_std * multiplier, asset.vertices.shape)
        asset.vertices += vertex_noise.astype(np.float32)
        
        # Add noise to joints if they exist
        if asset.joints is not None:
            joint_noise = np.random.normal(0, self.config.joint_noise_std * multiplier, asset.joints.shape)
            asset.joints += joint_noise.astype(np.float32)
            
            # Update matrix_local to reflect joint changes
            if asset.matrix_local is not None:
                asset.matrix_local[:, :3, 3] = asset.joints
        
        return asset
    
    def apply_scale_augmentation(self, asset: Asset, difficulty: DifficultyLevel) -> Asset:
        """
        Apply random scaling.
        """
        multiplier = self.config.difficulty_multipliers[difficulty]
        scale_range = self.config.scale_range
        
        # Expand scale range based on difficulty
        min_scale = 1.0 - (1.0 - scale_range[0]) * multiplier
        max_scale = 1.0 + (scale_range[1] - 1.0) * multiplier
        
        scale_factor = np.random.uniform(min_scale, max_scale)
        
        # Scale vertices
        asset.vertices *= scale_factor
        
        # Scale joints
        if asset.joints is not None:
            asset.joints *= scale_factor
            
            # Update matrix_local
            if asset.matrix_local is not None:
                asset.matrix_local[:, :3, 3] = asset.joints
        
        return asset
    
    def apply_rotation_augmentation(self, asset: Asset, difficulty: DifficultyLevel) -> Asset:
        """
        Apply random global rotation.
        """
        multiplier = self.config.difficulty_multipliers[difficulty]
        max_angle = self.config.rotation_angle_range * multiplier
        
        # Random rotation around Y-axis (up vector)
        angle = np.random.uniform(-max_angle, max_angle) * np.pi / 180
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        
        rotation_matrix = np.array([
            [cos_a, 0, sin_a],
            [0, 1, 0],
            [-sin_a, 0, cos_a]
        ], dtype=np.float32)
        
        # Rotate vertices
        asset.vertices = (rotation_matrix @ asset.vertices.T).T
        
        # Rotate joints
        if asset.joints is not None:
            asset.joints = (rotation_matrix @ asset.joints.T).T
            
            # Update matrix_local
            if asset.matrix_local is not None:
                asset.matrix_local[:, :3, 3] = asset.joints
        
        # Rotate normals if they exist
        if asset.vertex_normals is not None:
            asset.vertex_normals = (rotation_matrix @ asset.vertex_normals.T).T
        
        return asset
    
    def augment_asset(self, asset: Asset, difficulty: DifficultyLevel, 
                     augmentation_types: List[str] = None) -> Asset:
        """
        Apply full augmentation pipeline to an asset.
        
        Args:
            asset: Asset to augment
            difficulty: Difficulty level
            augmentation_types: List of augmentation types to apply
                              ['random_pose', 'mocap', 'noise', 'scale', 'rotation']
        """
        if augmentation_types is None:
            augmentation_types = ['random_pose', 'mocap', 'noise', 'scale', 'rotation']
        
        # Create a copy to avoid modifying original
        augmented_asset = Asset(
            cls=asset.cls,
            id=asset.id,
            vertices=asset.vertices.copy(),
            vertex_normals=asset.vertex_normals.copy() if asset.vertex_normals is not None else None,
            faces=asset.faces.copy() if asset.faces is not None else None,
            face_normals=asset.face_normals.copy() if asset.face_normals is not None else None,
            joints=asset.joints.copy() if asset.joints is not None else None,
            skin=asset.skin.copy() if asset.skin is not None else None,
            parents=asset.parents.copy() if asset.parents is not None else None,
            names=asset.names.copy() if asset.names is not None else None,
            matrix_local=asset.matrix_local.copy() if asset.matrix_local is not None else None
        )
        
        # Apply augmentations in sequence
        if 'scale' in augmentation_types:
            augmented_asset = self.apply_scale_augmentation(augmented_asset, difficulty)
        
        if 'rotation' in augmentation_types:
            augmented_asset = self.apply_rotation_augmentation(augmented_asset, difficulty)
        
        if 'random_pose' in augmentation_types:
            augmented_asset = self.apply_random_pose(augmented_asset, difficulty)
        
        if 'mocap' in augmentation_types:
            augmented_asset = self.apply_mocap_pose(augmented_asset, difficulty)
        
        if 'noise' in augmentation_types:
            augmented_asset = self.apply_noise_augmentation(augmented_asset, difficulty)
        
        return augmented_asset
    
    def create_difficulty_configs(self) -> Dict[DifficultyLevel, AugmentationConfig]:
        """
        Create different configurations for each difficulty level.
        """
        configs = {}
        
        # Easy configuration
        easy_config = AugmentationConfig(
            random_pose_angle=15.0,
            random_pose_probability=0.3,
            mocap_probability=0.2,
            vertex_noise_std=0.0005,
            joint_noise_std=0.0005,
            scale_range=(0.95, 1.05),
            rotation_angle_range=10.0
        )
        configs[DifficultyLevel.EASY] = easy_config
        
        # Medium configuration (default)
        medium_config = AugmentationConfig()
        configs[DifficultyLevel.MEDIUM] = medium_config
        
        # Hard configuration
        hard_config = AugmentationConfig(
            random_pose_angle=45.0,
            random_pose_probability=0.7,
            mocap_probability=0.5,
            vertex_noise_std=0.002,
            joint_noise_std=0.002,
            scale_range=(0.8, 1.2),
            rotation_angle_range=25.0
        )
        configs[DifficultyLevel.HARD] = hard_config
        
        # Extreme configuration
        extreme_config = AugmentationConfig(
            random_pose_angle=60.0,
            random_pose_probability=0.8,
            mocap_probability=0.6,
            vertex_noise_std=0.003,
            joint_noise_std=0.003,
            scale_range=(0.7, 1.3),
            rotation_angle_range=35.0
        )
        configs[DifficultyLevel.EXTREME] = extreme_config
        
        return configs

if __name__ == "__main__":
    # Test the augmentation pipeline
    config = AugmentationConfig()
    pipeline = DataAugmentationPipeline(config)
    
    print(f"Loaded {len(pipeline.mocap_data)} motion capture poses")
    print("Augmentation pipeline ready!")