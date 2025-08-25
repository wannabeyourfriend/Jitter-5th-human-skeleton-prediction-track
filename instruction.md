# Track-B Guide

## Data Preparation

After unzipping the data, rename the folder to `data` and place it in the project's root directory.

## Model Training

### Skeleton Model Training

```bash
HARD=1 bash launch/train_skeleton.sh --random_pose 1
```

### Skinning Model Training

```bash
HARD=1 bash launch/train_skin.sh --random_pose 1
```

## Running Prediction

### Skeleton Prediction

```bash
HARD=1 bash launch/predict_skeleton.sh
```

### Skinning Prediction

```bash
HARD=1 bash launch/predict_skin.sh
```

## Changes in B-List Task

### 1\. Increased Skeleton Count

  - A-List: 22 coarse bones
  - B-List: 52 bones (30 additional hand bones)
  - See `dataset/format.py` for skeleton topology details.

### 2\. Changes in Input Pose

  - A-List: T-pose or A-pose only
  - B-List: Added arbitrary pose prediction capability
  - Test data: Data with id \> 10000 in `data/test/mixamo` and `data/test/vroid`
  - Data generation: Based on static poses with id-10000 + random frames from `data/track` motion capture sequences

## Arbitrary Motion Data Augmentation

### Using Motion Capture Sequences for Data Augmentation

```python
import numpy as np
from dataset.asset import Asset

# Load motion capture data
matrix_basis = np.load('data/track/0.npz')['matrix_basis'][0]
asset = Asset.load("data/train/vroid/0.npz")

# Apply motion
asset.apply_matrix_basis(matrix_basis)
asset.export_mesh('res.obj')  # Export to view
```

### Using Random Pose Augmentation

```python
from dataset.asset import Asset

# Load asset
asset = Asset.load("data/train/vroid/0.npz")

# Generate random motion
matrix_basis = asset.get_random_matrix_basis(30.0)
asset.apply_matrix_basis(matrix_basis)
asset.export_mesh('res.obj')  # Export to view
```

### Dataset Reference

For the specific implementation, refer to: `dataset/dataset.py/RigDataset/__getitem__`

## Motion Export and Visualization

### Install bone-inspector package

```bash
pip install git+https://github.com/czpcf/bone-inspector.git
```

### Generate FBX animation files

```bash
python transfer.py
```

### View animation in Blender

1.  Open Blender
2.  Select `File` -\> `Import` -\> `FBX`
3.  Import the generated `ani.fbx` file
4.  Press the space bar to play the animation

## Visualization Environment Setup

### Create debug environment

```bash
conda create -n jittor_comp_human_debug python=3.11
conda activate jittor_comp_human_debug
pip install -r requirements_debug.txt
```

### Visualization Tools

#### Method 1: VSCode Plugin

  - Install the `vscode-3d-preview` plugin
  - View 3D files directly in VSCode

#### Method 2: 3D Modeling Software

  - Use professional 3D modeling software like Blender
  - Import the generated obj files for viewing

### Visualization API

  - View the `Exporter` class in `dataset/exporter.py`
  - Refer to the `debug_example.py` example file
  - Use APIs starting with `_render` for rendering

## Data Structure Description

### Motion Capture Data Format

  - File location: `data/track/*.npz`
  - Fields included:
      - `matrix_basis`: Rotation matrix of shape `(frame, J, 4, 4)`
      - `offset`: Root bone displacement (usually can be ignored)
  - Parameter description:
      - `frame`: Total number of frames
      - `J=52`: Number of bones
      - Last two dimensions: 4x4 rotation matrix

### Original Motion Files

  - Location: `data/animation`
  - Source: [Mixamo](https://www.mixamo.com)
  - Purpose: Provides a reference for standard motions

## Notes

1.  **Skinning Accuracy**: Even small skinning errors can cause noticeable artifacts during visualization.
2.  **Skeleton Compatibility**: Motion capture sequences share a single skeleton, while training set skeletons vary, so pay attention to deviations.
3.  **Data Augmentation Strategy**: It is recommended to combine motion capture data and random poses for training.
4.  **Submission Format**: The final prediction file structure should remain consistent with the A-List.