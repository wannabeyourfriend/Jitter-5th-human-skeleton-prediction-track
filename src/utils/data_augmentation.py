#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据增强脚本 - 扩展训练数据集为动作丰富数据集

该脚本使用两种数据增强策略：
1. 使用动捕序列进行数据增强
2. 使用随机pose进行数据增强
"""

import os
import sys
import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm
import random

# 添加src目录到Python路径
src_path = Path(__file__).parent / 'src'
sys.path.insert(0, str(src_path))

from dataset.asset import Asset

def load_motion_capture_data(track_dir):
    """
    加载所有动捕数据
    
    Args:
        track_dir (str): 动捕数据目录路径
        
    Returns:
        list: 包含所有动捕序列的matrix_basis数据
    """
    motion_data = []
    track_files = sorted([f for f in os.listdir(track_dir) if f.endswith('.npz')])
    
    print(f"加载动捕数据，共找到 {len(track_files)} 个文件")
    
    for track_file in track_files:
        track_path = os.path.join(track_dir, track_file)
        data = np.load(track_path)
        matrix_basis = data['matrix_basis']  # shape: (frame, J, 4, 4)
        
        # 将每一帧作为独立的动作
        for frame_idx in range(matrix_basis.shape[0]):
            motion_data.append(matrix_basis[frame_idx])  # shape: (J, 4, 4)
            
        print(f"从 {track_file} 加载了 {matrix_basis.shape[0]} 帧动作")
    
    print(f"总共加载了 {len(motion_data)} 个动作帧")
    return motion_data

def get_asset_files(data_dir):
    """
    获取所有训练数据文件路径
    
    Args:
        data_dir (str): 训练数据目录路径
        
    Returns:
        list: 所有.npz文件的路径列表
    """
    asset_files = []
    
    for category in ['mixamo', 'vroid']:
        category_dir = os.path.join(data_dir, category)
        if os.path.exists(category_dir):
            files = [os.path.join(category, f) for f in os.listdir(category_dir) if f.endswith('.npz')]
            asset_files.extend(files)
            print(f"从 {category} 目录找到 {len(files)} 个文件")
    
    return sorted(asset_files)

def augment_with_motion_capture(asset_path, data_dir, motion_data, output_dir, num_augmentations=5):
    """
    使用动捕数据进行数据增强
    
    Args:
        asset_path (str): 原始资产文件路径
        data_dir (str): 数据根目录
        motion_data (list): 动捕数据列表
        output_dir (str): 输出目录
        num_augmentations (int): 每个原始文件生成的增强数量
    """
    # 加载原始资产
    full_asset_path = os.path.join(data_dir, asset_path)
    asset = Asset.load(full_asset_path)
    
    # 随机选择动捕数据进行增强
    selected_motions = random.sample(motion_data, min(num_augmentations, len(motion_data)))
    
    for i, matrix_basis in enumerate(selected_motions):
        # 创建资产副本
        augmented_asset = Asset.load(full_asset_path)
        
        # 应用动捕动作
        augmented_asset.apply_matrix_basis(matrix_basis)
        
        # 生成输出文件名
        base_name = os.path.splitext(asset_path)[0]
        category = os.path.dirname(asset_path)
        output_filename = f"{base_name}_mocap_{i}.npz"
        output_path = os.path.join(output_dir, category, output_filename)
        
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 保存增强后的数据
        augmented_asset.save(output_path)

def augment_with_random_pose(asset_path, data_dir, output_dir, num_augmentations=5, random_angle=30.0):
    """
    使用随机pose进行数据增强
    
    Args:
        asset_path (str): 原始资产文件路径
        data_dir (str): 数据根目录
        output_dir (str): 输出目录
        num_augmentations (int): 每个原始文件生成的增强数量
        random_angle (float): 随机角度范围（度）
    """
    # 加载原始资产
    full_asset_path = os.path.join(data_dir, asset_path)
    asset = Asset.load(full_asset_path)
    
    for i in range(num_augmentations):
        # 创建资产副本
        augmented_asset = Asset.load(full_asset_path)
        
        # 生成随机动作
        matrix_basis = augmented_asset.get_random_matrix_basis(random_angle)
        
        # 应用随机动作
        augmented_asset.apply_matrix_basis(matrix_basis)
        
        # 生成输出文件名
        base_name = os.path.splitext(asset_path)[0]
        category = os.path.dirname(asset_path)
        output_filename = f"{base_name}_random_{i}.npz"
        output_path = os.path.join(output_dir, category, output_filename)
        
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 保存增强后的数据
        augmented_asset.save(output_path)

def copy_original_data(asset_files, data_dir, output_dir):
    """
    复制原始数据到输出目录
    
    Args:
        asset_files (list): 原始文件列表
        data_dir (str): 原始数据目录
        output_dir (str): 输出目录
    """
    print("复制原始数据...")
    
    for asset_path in tqdm(asset_files, desc="复制原始文件"):
        src_path = os.path.join(data_dir, asset_path)
        dst_path = os.path.join(output_dir, asset_path)
        
        # 确保输出目录存在
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        
        # 复制文件
        import shutil
        shutil.copy2(src_path, dst_path)

def main():
    parser = argparse.ArgumentParser(description='数据增强脚本 - 扩展训练数据集')
    parser.add_argument('--data_dir', type=str, default='src/data/train', 
                       help='训练数据目录路径')
    parser.add_argument('--track_dir', type=str, default='src/data/track', 
                       help='动捕数据目录路径')
    parser.add_argument('--output_dir', type=str, default='src/data/train_augmented', 
                       help='输出目录路径')
    parser.add_argument('--mocap_augmentations', type=int, default=3, 
                       help='每个文件使用动捕数据生成的增强数量')
    parser.add_argument('--random_augmentations', type=int, default=3, 
                       help='每个文件使用随机pose生成的增强数量')
    parser.add_argument('--random_angle', type=float, default=30.0, 
                       help='随机pose的角度范围（度）')
    parser.add_argument('--seed', type=int, default=42, 
                       help='随机种子')
    parser.add_argument('--sample_ratio', type=float, default=1.0, 
                       help='采样比例，用于处理部分数据（0.0-1.0）')
    
    args = parser.parse_args()
    
    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    print("=== 数据增强脚本开始 ===")
    print(f"训练数据目录: {args.data_dir}")
    print(f"动捕数据目录: {args.track_dir}")
    print(f"输出目录: {args.output_dir}")
    print(f"动捕增强数量: {args.mocap_augmentations}")
    print(f"随机增强数量: {args.random_augmentations}")
    print(f"随机角度范围: {args.random_angle}度")
    print(f"采样比例: {args.sample_ratio}")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载动捕数据
    motion_data = load_motion_capture_data(args.track_dir)
    
    # 获取所有训练文件
    asset_files = get_asset_files(args.data_dir)
    
    # 根据采样比例选择文件
    if args.sample_ratio < 1.0:
        num_samples = int(len(asset_files) * args.sample_ratio)
        asset_files = random.sample(asset_files, num_samples)
        print(f"采样 {num_samples} 个文件进行处理")
    
    print(f"总共处理 {len(asset_files)} 个文件")
    
    # 复制原始数据
    copy_original_data(asset_files, args.data_dir, args.output_dir)
    
    # 进行数据增强
    print("\n开始数据增强...")
    
    for asset_path in tqdm(asset_files, desc="数据增强进度"):
        try:
            # 使用动捕数据增强
            if args.mocap_augmentations > 0:
                augment_with_motion_capture(
                    asset_path, args.data_dir, motion_data, 
                    args.output_dir, args.mocap_augmentations
                )
            
            # 使用随机pose增强
            if args.random_augmentations > 0:
                augment_with_random_pose(
                    asset_path, args.data_dir, args.output_dir, 
                    args.random_augmentations, args.random_angle
                )
                
        except Exception as e:
            print(f"\n处理文件 {asset_path} 时出错: {e}")
            continue
    
    # 统计结果
    print("\n=== 数据增强完成 ===")
    
    # 统计输出目录中的文件数量
    total_files = 0
    for category in ['mixamo', 'vroid']:
        category_dir = os.path.join(args.output_dir, category)
        if os.path.exists(category_dir):
            files = [f for f in os.listdir(category_dir) if f.endswith('.npz')]
            total_files += len(files)
            print(f"{category} 目录: {len(files)} 个文件")
    
    print(f"原始文件数量: {len(asset_files)}")
    print(f"增强后总文件数量: {total_files}")
    print(f"增强倍数: {total_files / len(asset_files):.2f}x")
    print(f"输出目录: {args.output_dir}")

if __name__ == '__main__':
    main()