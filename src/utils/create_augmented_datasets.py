#!/usr/bin/env python3
"""
Main script to create augmented datasets with multiple difficulty levels.

Usage:
    python create_augmented_datasets.py --data_root data --output_root data_augmented --num_aug 5
"""

import argparse
import os
import sys
from pathlib import Path

# Add src directory to path
src_dir = Path(__file__).parent
sys.path.insert(0, str(src_dir))

from utils.data_list_manager import DataListManager
from utils.data_augmentation_pipeline import DifficultyLevel
from utils.augmented_dataset_generator import AugmentedDatasetGenerator

def main():
    parser = argparse.ArgumentParser(
        description="Create augmented datasets with multiple difficulty levels"
    )
    
    parser.add_argument(
        '--data_root', 
        type=str, 
        default='data',
        help='Root directory containing original data'
    )
    
    parser.add_argument(
        '--output_root', 
        type=str, 
        default='data_augmented',
        help='Root directory for augmented datasets'
    )
    
    parser.add_argument(
        '--num_aug', 
        type=int, 
        default=5,
        help='Number of augmented versions per sample'
    )
    
    parser.add_argument(
        '--max_samples', 
        type=int, 
        default=None,
        help='Maximum number of samples to process (for testing)'
    )
    
    parser.add_argument(
        '--difficulty', 
        type=str, 
        choices=['easy', 'medium', 'hard', 'extreme', 'all'],
        default='all',
        help='Difficulty level to generate'
    )
    
    parser.add_argument(
        '--num_workers', 
        type=int, 
        default=None,
        help='Number of worker processes'
    )
    
    parser.add_argument(
        '--no_original', 
        action='store_true',
        help='Do not include original samples in augmented dataset'
    )
    
    parser.add_argument(
        '--create_lists_only', 
        action='store_true',
        help='Only create data list files, do not generate augmented data'
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Data Augmentation Pipeline")
    print("=" * 60)
    print(f"Data root: {args.data_root}")
    print(f"Output root: {args.output_root}")
    print(f"Augmentations per sample: {args.num_aug}")
    print(f"Difficulty: {args.difficulty}")
    print(f"Include original: {not args.no_original}")
    print(f"Max samples: {args.max_samples or 'unlimited'}")
    print(f"Workers: {args.num_workers or 'auto'}")
    print()
    
    # Check if data directory exists
    if not os.path.exists(args.data_root):
        print(f"Error: Data directory {args.data_root} does not exist")
        print("Please ensure the data directory is properly set up.")
        return 1
    
    # Initialize data manager
    data_manager = DataListManager(args.data_root)
    
    # Create data lists if they don't exist
    print("Setting up data lists...")
    data_manager.create_data_lists_if_missing()
    data_manager.load_data_lists()
    
    available_samples = data_manager.get_available_train_samples()
    if not available_samples:
        print("Error: No training samples found")
        return 1
    
    print(f"Found {len(available_samples)} available training samples")
    
    if args.create_lists_only:
        print("Data lists created successfully. Exiting.")
        return 0
    
    # Initialize dataset generator
    generator = AugmentedDatasetGenerator(
        data_root=args.data_root,
        output_root=args.output_root,
        num_augmentations_per_sample=args.num_aug,
        num_workers=args.num_workers
    )
    
    try:
        if args.difficulty == 'all':
            # Generate all difficulty levels
            generator.generate_all_difficulties(
                include_original=not args.no_original,
                max_samples_per_difficulty=args.max_samples
            )
        else:
            # Generate specific difficulty level
            difficulty = DifficultyLevel(args.difficulty)
            generator.setup_output_directories()
            generator.generate_augmented_dataset(
                difficulty,
                include_original=not args.no_original,
                max_samples=args.max_samples
            )
        
        print("\n" + "=" * 60)
        print("Data augmentation completed successfully!")
        print("=" * 60)
        print(f"Augmented datasets saved to: {args.output_root}")
        print()
        print("Directory structure:")
        for difficulty in DifficultyLevel:
            difficulty_dir = os.path.join(args.output_root, difficulty.value)
            if os.path.exists(difficulty_dir):
                print(f"  {difficulty.value}/")
                for split in ['train', 'val', 'test']:
                    split_dir = os.path.join(difficulty_dir, split)
                    if os.path.exists(split_dir):
                        count = sum(len(files) for _, _, files in os.walk(split_dir) if files)
                        print(f"    {split}/ ({count} files)")
        
        print("\nTo use the augmented datasets, update your training scripts to point to:")
        for difficulty in DifficultyLevel:
            difficulty_dir = os.path.join(args.output_root, difficulty.value)
            if os.path.exists(difficulty_dir):
                print(f"  {difficulty.value}: --data_root {difficulty_dir}")
        
        return 0
        
    except KeyboardInterrupt:
        print("\nOperation cancelled by user")
        return 1
    except Exception as e:
        print(f"\nError during augmentation: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())