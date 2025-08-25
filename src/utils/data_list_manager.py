import os
from typing import List, Set, Dict, Tuple
import numpy as np
from pathlib import Path

class DataListManager:
    """
    Manages train, validation, and test data lists.
    Ensures train samples exclude those in val and test sets.
    """
    
    def __init__(self, data_root: str = "data"):
        self.data_root = data_root
        self.train_list_path = os.path.join(data_root, "train_list.txt")
        self.val_list_path = os.path.join(data_root, "val_list.txt")
        self.test_list_path = os.path.join(data_root, "test_list.txt")
        
        self.train_samples: List[str] = []
        self.val_samples: List[str] = []
        self.test_samples: List[str] = []
        self.available_train_samples: List[str] = []
        
    def load_data_lists(self) -> bool:
        """
        Load existing data lists from files.
        Returns True if successful, False otherwise.
        """
        try:
            # Load train list
            if os.path.exists(self.train_list_path):
                with open(self.train_list_path, 'r') as f:
                    self.train_samples = [line.strip() for line in f.readlines() if line.strip()]
                print(f"Loaded {len(self.train_samples)} training samples")
            
            # Load validation list
            if os.path.exists(self.val_list_path):
                with open(self.val_list_path, 'r') as f:
                    self.val_samples = [line.strip() for line in f.readlines() if line.strip()]
                print(f"Loaded {len(self.val_samples)} validation samples")
            
            # Load test list
            if os.path.exists(self.test_list_path):
                with open(self.test_list_path, 'r') as f:
                    self.test_samples = [line.strip() for line in f.readlines() if line.strip()]
                print(f"Loaded {len(self.test_samples)} test samples")
            
            return True
        except Exception as e:
            print(f"Error loading data lists: {e}")
            return False
    
    def discover_data_samples(self, train_dir: str = "train") -> List[str]:
        """
        Discover all available data samples in the training directory.
        """
        train_path = os.path.join(self.data_root, train_dir)
        samples = []
        
        if not os.path.exists(train_path):
            print(f"Warning: Training directory {train_path} does not exist")
            return samples
        
        # Walk through all subdirectories to find .npz files
        for root, dirs, files in os.walk(train_path):
            for file in files:
                if file.endswith('.npz'):
                    # Get relative path from data_root
                    full_path = os.path.join(root, file)
                    rel_path = os.path.relpath(full_path, self.data_root)
                    samples.append(rel_path)
        
        print(f"Discovered {len(samples)} data samples in {train_path}")
        return samples
    
    def get_available_train_samples(self) -> List[str]:
        """
        Get training samples that are not in validation or test sets.
        """
        if not self.train_samples:
            # If no train list exists, discover from directory
            all_samples = self.discover_data_samples()
        else:
            all_samples = self.train_samples.copy()
        
        # Convert to sets for efficient lookup
        val_set = set(self.val_samples)
        test_set = set(self.test_samples)
        
        # Filter out validation and test samples
        self.available_train_samples = [
            sample for sample in all_samples 
            if sample not in val_set and sample not in test_set
        ]
        
        print(f"Available training samples: {len(self.available_train_samples)}")
        print(f"Excluded validation samples: {len(val_set)}")
        print(f"Excluded test samples: {len(test_set)}")
        
        return self.available_train_samples
    
    def create_data_lists_if_missing(self):
        """
        Create data list files if they don't exist.
        """
        os.makedirs(self.data_root, exist_ok=True)
        
        # Discover all samples
        all_samples = self.discover_data_samples()
        
        if not all_samples:
            print("No data samples found. Please ensure data directory exists.")
            return
        
        # If lists don't exist, create them with default splits
        if not os.path.exists(self.train_list_path):
            # Use 80% for training
            np.random.shuffle(all_samples)
            train_size = int(0.8 * len(all_samples))
            train_samples = all_samples[:train_size]
            
            with open(self.train_list_path, 'w') as f:
                for sample in train_samples:
                    f.write(f"{sample}\n")
            print(f"Created train_list.txt with {len(train_samples)} samples")
        
        if not os.path.exists(self.val_list_path):
            # Use 10% for validation
            remaining_samples = all_samples[train_size:]
            val_size = int(0.5 * len(remaining_samples))
            val_samples = remaining_samples[:val_size]
            
            with open(self.val_list_path, 'w') as f:
                for sample in val_samples:
                    f.write(f"{sample}\n")
            print(f"Created val_list.txt with {len(val_samples)} samples")
        
        if not os.path.exists(self.test_list_path):
            # Use remaining 10% for testing
            test_samples = remaining_samples[val_size:]
            
            with open(self.test_list_path, 'w') as f:
                for sample in test_samples:
                    f.write(f"{sample}\n")
            print(f"Created test_list.txt with {len(test_samples)} samples")
    
    def save_augmented_train_list(self, augmented_samples: List[str], suffix: str = "_augmented"):
        """
        Save augmented training samples to a new list file.
        """
        output_path = self.train_list_path.replace(".txt", f"{suffix}.txt")
        
        with open(output_path, 'w') as f:
            for sample in augmented_samples:
                f.write(f"{sample}\n")
        
        print(f"Saved {len(augmented_samples)} augmented samples to {output_path}")
        return output_path
    
    def get_sample_info(self, sample_path: str) -> Dict:
        """
        Extract information from sample path (cls, id, etc.)
        """
        # Parse path like "train/vroid/0.npz" or "train/mixamo/1.npz"
        parts = sample_path.split('/')
        if len(parts) >= 3:
            cls = parts[-2]  # vroid or mixamo
            filename = parts[-1]
            id_str = filename.replace('.npz', '')
            try:
                sample_id = int(id_str)
            except ValueError:
                sample_id = 0
            
            return {
                'cls': cls,
                'id': sample_id,
                'filename': filename,
                'full_path': sample_path
            }
        
        return {
            'cls': 'unknown',
            'id': 0,
            'filename': os.path.basename(sample_path),
            'full_path': sample_path
        }

if __name__ == "__main__":
    # Test the data list manager
    manager = DataListManager()
    manager.create_data_lists_if_missing()
    manager.load_data_lists()
    available_samples = manager.get_available_train_samples()
    
    print(f"\nSample info for first few samples:")
    for i, sample in enumerate(available_samples[:5]):
        info = manager.get_sample_info(sample)
        print(f"{i+1}. {info}")