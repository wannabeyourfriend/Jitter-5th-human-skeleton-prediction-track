import os
import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import shutil
from tqdm import tqdm
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing as mp

from dataset.asset import Asset
from data_list_manager import DataListManager
from data_augmentation_pipeline import DataAugmentationPipeline, DifficultyLevel, AugmentationConfig

class AugmentedDatasetGenerator:
    """
    Generates augmented datasets with multiple difficulty levels.
    """
    
    def __init__(self, 
                 data_root: str = "data",
                 output_root: str = "data_augmented",
                 num_augmentations_per_sample: int = 5,
                 num_workers: int = None):
        
        self.data_root = data_root
        self.output_root = output_root
        self.num_augmentations_per_sample = num_augmentations_per_sample
        self.num_workers = num_workers or min(8, mp.cpu_count())
        
        self.data_manager = DataListManager(data_root)
        self.pipelines = {}
        
        # Initialize augmentation pipelines for each difficulty
        configs = DataAugmentationPipeline().create_difficulty_configs()
        for difficulty, config in configs.items():
            self.pipelines[difficulty] = DataAugmentationPipeline(config)
    
    def setup_output_directories(self):
        """
        Create output directory structure.
        """
        os.makedirs(self.output_root, exist_ok=True)
        
        for difficulty in DifficultyLevel:
            difficulty_dir = os.path.join(self.output_root, difficulty.value)
            os.makedirs(difficulty_dir, exist_ok=True)
            
            # Create subdirectories for different data types
            for subdir in ['train', 'val', 'test']:
                os.makedirs(os.path.join(difficulty_dir, subdir), exist_ok=True)
                
                # Create class subdirectories
                for cls in ['vroid', 'mixamo']:
                    os.makedirs(os.path.join(difficulty_dir, subdir, cls), exist_ok=True)
    
    def augment_single_sample(self, 
                            sample_path: str, 
                            difficulty: DifficultyLevel,
                            output_dir: str,
                            sample_info: Dict) -> List[str]:
        """
        Augment a single sample and save the results.
        
        Returns:
            List of paths to generated augmented samples
        """
        try:
            # Load original asset
            full_sample_path = os.path.join(self.data_root, sample_path)
            if not os.path.exists(full_sample_path):
                print(f"Warning: Sample {full_sample_path} not found")
                return []
            
            original_asset = Asset.load(full_sample_path)
            pipeline = self.pipelines[difficulty]
            
            generated_paths = []
            
            # Generate multiple augmented versions
            for aug_idx in range(self.num_augmentations_per_sample):
                # Create augmented asset
                augmented_asset = pipeline.augment_asset(original_asset, difficulty)
                
                # Generate new ID for augmented sample
                base_id = sample_info['id']
                new_id = base_id * 1000 + aug_idx + 1  # Ensure unique IDs
                augmented_asset.id = new_id
                
                # Create output path
                cls = sample_info['cls']
                output_subdir = os.path.join(output_dir, cls)
                os.makedirs(output_subdir, exist_ok=True)
                
                output_filename = f"{new_id}.npz"
                output_path = os.path.join(output_subdir, output_filename)
                
                # Save augmented asset
                self._save_asset(augmented_asset, output_path)
                
                # Store relative path for list generation
                rel_path = os.path.relpath(output_path, os.path.join(self.output_root, difficulty.value))
                generated_paths.append(rel_path)
            
            return generated_paths
            
        except Exception as e:
            print(f"Error augmenting sample {sample_path}: {e}")
            return []
    
    def _save_asset(self, asset: Asset, output_path: str):
        """
        Save asset to npz file.
        """
        save_dict = {
            'cls': asset.cls,
            'id': asset.id,
            'vertices': asset.vertices,
            'faces': asset.faces,
        }
        
        if asset.vertex_normals is not None:
            save_dict['vertex_normals'] = asset.vertex_normals
        
        if asset.face_normals is not None:
            save_dict['face_normals'] = asset.face_normals
        
        if asset.joints is not None:
            save_dict['joints'] = asset.joints
        
        if asset.skin is not None:
            save_dict['skin'] = asset.skin
        
        if asset.parents is not None:
            save_dict['parents'] = np.array(asset.parents, dtype=object)
        
        if asset.names is not None:
            save_dict['names'] = np.array(asset.names, dtype=object)
        
        if asset.matrix_local is not None:
            save_dict['matrix_local'] = asset.matrix_local
        
        np.savez_compressed(output_path, **save_dict)
    
    def copy_original_samples(self, samples: List[str], output_dir: str) -> List[str]:
        """
        Copy original samples to output directory.
        
        Returns:
            List of paths to copied samples
        """
        copied_paths = []
        
        for sample_path in tqdm(samples, desc="Copying original samples"):
            try:
                src_path = os.path.join(self.data_root, sample_path)
                
                # Determine output path maintaining directory structure
                dst_path = os.path.join(output_dir, sample_path)
                os.makedirs(os.path.dirname(dst_path), exist_ok=True)
                
                # Copy file
                shutil.copy2(src_path, dst_path)
                
                # Store relative path
                rel_path = os.path.relpath(dst_path, output_dir)
                copied_paths.append(rel_path)
                
            except Exception as e:
                print(f"Error copying sample {sample_path}: {e}")
        
        return copied_paths
    
    def generate_augmented_dataset(self, 
                                 difficulty: DifficultyLevel,
                                 include_original: bool = True,
                                 max_samples: Optional[int] = None) -> Dict[str, List[str]]:
        """
        Generate augmented dataset for a specific difficulty level.
        
        Returns:
            Dictionary with 'train', 'val', 'test' keys containing sample paths
        """
        print(f"\nGenerating {difficulty.value} difficulty dataset...")
        
        # Setup output directory for this difficulty
        difficulty_dir = os.path.join(self.output_root, difficulty.value)
        
        # Load data lists
        self.data_manager.load_data_lists()
        available_train_samples = self.data_manager.get_available_train_samples()
        
        if max_samples:
            available_train_samples = available_train_samples[:max_samples]
        
        result_paths = {
            'train': [],
            'val': [],
            'test': []
        }
        
        # Process training samples with augmentation
        print(f"Augmenting {len(available_train_samples)} training samples...")
        train_output_dir = os.path.join(difficulty_dir, 'train')
        
        # Use multiprocessing for faster augmentation
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = []
            
            for sample_path in available_train_samples:
                sample_info = self.data_manager.get_sample_info(sample_path)
                future = executor.submit(
                    self.augment_single_sample,
                    sample_path,
                    difficulty,
                    train_output_dir,
                    sample_info
                )
                futures.append(future)
            
            # Collect results
            for future in tqdm(as_completed(futures), total=len(futures), desc="Augmenting samples"):
                augmented_paths = future.result()
                result_paths['train'].extend(augmented_paths)
        
        # Copy original training samples if requested
        if include_original:
            print("Including original training samples...")
            original_train_paths = self.copy_original_samples(available_train_samples, train_output_dir)
            result_paths['train'].extend(original_train_paths)
        
        # Copy validation samples (no augmentation)
        if self.data_manager.val_samples:
            print("Copying validation samples...")
            val_output_dir = os.path.join(difficulty_dir, 'val')
            val_paths = self.copy_original_samples(self.data_manager.val_samples, val_output_dir)
            result_paths['val'] = val_paths
        
        # Copy test samples (no augmentation)
        if self.data_manager.test_samples:
            print("Copying test samples...")
            test_output_dir = os.path.join(difficulty_dir, 'test')
            test_paths = self.copy_original_samples(self.data_manager.test_samples, test_output_dir)
            result_paths['test'] = test_paths
        
        # Generate data list files
        self._save_data_lists(difficulty_dir, result_paths)
        
        # Save generation statistics
        self._save_generation_stats(difficulty_dir, difficulty, result_paths)
        
        print(f"Generated {difficulty.value} dataset:")
        print(f"  Training samples: {len(result_paths['train'])}")
        print(f"  Validation samples: {len(result_paths['val'])}")
        print(f"  Test samples: {len(result_paths['test'])}")
        
        return result_paths
    
    def _save_data_lists(self, output_dir: str, paths: Dict[str, List[str]]):
        """
        Save train_list.txt, val_list.txt, and test_list.txt files.
        """
        for split, sample_paths in paths.items():
            if sample_paths:
                list_file = os.path.join(output_dir, f"{split}_list.txt")
                with open(list_file, 'w') as f:
                    for path in sorted(sample_paths):
                        f.write(f"{path}\n")
                print(f"Saved {split}_list.txt with {len(sample_paths)} samples")
    
    def _save_generation_stats(self, output_dir: str, difficulty: DifficultyLevel, paths: Dict[str, List[str]]):
        """
        Save generation statistics and configuration.
        """
        stats = {
            'difficulty': difficulty.value,
            'num_augmentations_per_sample': self.num_augmentations_per_sample,
            'total_samples': {
                'train': len(paths['train']),
                'val': len(paths['val']),
                'test': len(paths['test'])
            },
            'augmentation_config': {
                'random_pose_angle': self.pipelines[difficulty].config.random_pose_angle,
                'random_pose_probability': self.pipelines[difficulty].config.random_pose_probability,
                'mocap_probability': self.pipelines[difficulty].config.mocap_probability,
                'vertex_noise_std': self.pipelines[difficulty].config.vertex_noise_std,
                'joint_noise_std': self.pipelines[difficulty].config.joint_noise_std,
                'scale_range': self.pipelines[difficulty].config.scale_range,
                'rotation_angle_range': self.pipelines[difficulty].config.rotation_angle_range
            }
        }
        
        stats_file = os.path.join(output_dir, 'generation_stats.json')
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
    
    def generate_all_difficulties(self, 
                                include_original: bool = True,
                                max_samples_per_difficulty: Optional[int] = None):
        """
        Generate augmented datasets for all difficulty levels.
        """
        self.setup_output_directories()
        
        for difficulty in DifficultyLevel:
            try:
                self.generate_augmented_dataset(
                    difficulty, 
                    include_original=include_original,
                    max_samples=max_samples_per_difficulty
                )
            except Exception as e:
                print(f"Error generating {difficulty.value} dataset: {e}")
                continue
        
        print(f"\nAll augmented datasets generated in: {self.output_root}")

if __name__ == "__main__":
    # Example usage
    generator = AugmentedDatasetGenerator(
        data_root="data",
        output_root="data_augmented",
        num_augmentations_per_sample=3,  # Generate 3 augmented versions per sample
        num_workers=4
    )
    
    # Generate datasets for all difficulty levels
    generator.generate_all_difficulties(
        include_original=True,
        max_samples_per_difficulty=100  # Limit for testing
    )