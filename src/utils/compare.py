import numpy as np
import os
from dataset.asset import Asset

def compare_npz_files(file1_path, file2_path):
    """
    比较两个npz文件的内容差异
    """
    print(f"比较文件:")
    print(f"文件1: {file1_path}")
    print(f"文件2: {file2_path}")
    print("=" * 60)
    
    # 检查文件是否存在
    if not os.path.exists(file1_path):
        print(f"错误: 文件 {file1_path} 不存在")
        return
    if not os.path.exists(file2_path):
        print(f"错误: 文件 {file2_path} 不存在")
        return
    
    # 加载npz文件
    try:
        data1 = np.load(file1_path, allow_pickle=True)
        data2 = np.load(file2_path, allow_pickle=True)
        
        # 转换为字典格式
        dict1 = {n: v[()] for (n, v) in data1.items()}
        dict2 = {n: v[()] for (n, v) in data2.items()}
        
        print("文件加载成功!")
        print()
        
    except Exception as e:
        print(f"加载文件时出错: {e}")
        return
    
    # 比较键（字段）
    keys1 = set(dict1.keys())
    keys2 = set(dict2.keys())
    
    print("1. 字段比较:")
    print(f"文件1的字段: {sorted(keys1)}")
    print(f"文件2的字段: {sorted(keys2)}")
    
    common_keys = keys1 & keys2
    only_in_1 = keys1 - keys2
    only_in_2 = keys2 - keys1
    
    if only_in_1:
        print(f"仅在文件1中存在的字段: {sorted(only_in_1)}")
    if only_in_2:
        print(f"仅在文件2中存在的字段: {sorted(only_in_2)}")
    print(f"共同字段: {sorted(common_keys)}")
    print()
    
    # 比较共同字段的内容
    print("2. 字段内容比较:")
    for key in sorted(common_keys):
        val1 = dict1[key]
        val2 = dict2[key]
        
        print(f"\n字段 '{key}':")
        
        # 比较类型
        if type(val1) != type(val2):
            print(f"  类型不同: {type(val1)} vs {type(val2)}")
            continue
            
        # 如果是numpy数组
        if isinstance(val1, np.ndarray):
            print(f"  文件1形状: {val1.shape}, 数据类型: {val1.dtype}")
            print(f"  文件2形状: {val2.shape}, 数据类型: {val2.dtype}")
            
            if val1.shape != val2.shape:
                print(f"  ⚠️  形状不同!")
            elif val1.dtype != val2.dtype:
                print(f"  ⚠️  数据类型不同!")
            else:
                # 比较数值
                if np.array_equal(val1, val2):
                    print(f"  ✅ 内容完全相同")
                else:
                    diff = np.abs(val1 - val2)
                    max_diff = np.max(diff)
                    mean_diff = np.mean(diff)
                    print(f"  ⚠️  内容不同 - 最大差异: {max_diff:.6f}, 平均差异: {mean_diff:.6f}")
                    
                    # 显示一些统计信息
                    print(f"     文件1 - 最小值: {np.min(val1):.6f}, 最大值: {np.max(val1):.6f}, 均值: {np.mean(val1):.6f}")
                    print(f"     文件2 - 最小值: {np.min(val2):.6f}, 最大值: {np.max(val2):.6f}, 均值: {np.mean(val2):.6f}")
        
        # 如果是列表
        elif isinstance(val1, (list, tuple)):
            print(f"  文件1长度: {len(val1)}")
            print(f"  文件2长度: {len(val2)}")
            if val1 == val2:
                print(f"  ✅ 内容完全相同")
            else:
                print(f"  ⚠️  内容不同")
                print(f"     文件1: {val1}")
                print(f"     文件2: {val2}")
        
        # 如果是标量
        else:
            print(f"  文件1值: {val1}")
            print(f"  文件2值: {val2}")
            if val1 == val2:
                print(f"  ✅ 值相同")
            else:
                print(f"  ⚠️  值不同")
    
    print("\n" + "=" * 60)
    print("比较完成!")
    
    # 尝试使用Asset类加载并比较
    print("\n3. 使用Asset类加载比较:")
    try:
        asset1 = Asset.load(file1_path)
        asset2 = Asset.load(file2_path)
        
        print(f"Asset1 - 顶点数: {asset1.N}, 关节数: {asset1.J if asset1.joints is not None else 0}")
        print(f"Asset2 - 顶点数: {asset2.N}, 关节数: {asset2.J if asset2.joints is not None else 0}")
        print(f"Asset1 - cls: {asset1.cls}, id: {asset1.id}")
        print(f"Asset2 - cls: {asset2.cls}, id: {asset2.id}")
        
    except Exception as e:
        print(f"使用Asset类加载时出错: {e}")

if __name__ == "__main__":
    # 设置文件路径
    file1 = "data/track/0.npz"
    file2 = "data/train/vroid/1904.npz"
    
    # 如果文件不在当前目录，可能需要添加完整路径
    # 根据项目结构，数据文件可能在不同位置
    possible_data_roots = [
        ".",  # 当前目录
        "src",  # src目录
        "../data",  # 上级data目录
        "/path/to/your/data"  # 请根据实际情况修改
    ]
    
    found_files = False
    for root in possible_data_roots:
        path1 = os.path.join(root, file1)
        path2 = os.path.join(root, file2)
        
        if os.path.exists(path1) and os.path.exists(path2):
            print(f"在 {root} 目录下找到文件")
            compare_npz_files(path1, path2)
            found_files = True
            break
    
    if not found_files:
        print("未找到指定的npz文件，请检查文件路径:")
        print(f"查找的文件: {file1}, {file2}")
        print(f"查找的目录: {possible_data_roots}")
        print("\n请手动指定正确的文件路径:")
        print("compare_npz_files('path/to/315.npz', 'path/to/1315.npz')")