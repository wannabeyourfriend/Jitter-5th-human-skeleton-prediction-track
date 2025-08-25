# import jittor as jt
# from jittor import nn
# from jittor import init
# from jittor.contrib import concat
# import numpy as np
# import sys

# # Import the PCT model components
# from PCT.networks.cls.pct import Point_Transformer, Point_Transformer2, Point_Transformer_Last, SA_Layer, Local_op, sample_and_group

# class SimpleSkeletonModel(nn.Module):
    
#     def __init__(self, feat_dim: int, output_channels: int):
#         super().__init__()
#         self.feat_dim           = feat_dim
#         self.output_channels    = output_channels
        
#         self.transformer = Point_Transformer(output_channels=feat_dim)
#         self.mlp = nn.Sequential(
#             nn.Linear(feat_dim, 512),
#             nn.BatchNorm1d(512),
#             nn.ReLU(),
#             nn.Linear(512, output_channels),
#         )
    
#     def execute(self, vertices: jt.Var):
#         x = self.transformer(vertices)
#         return self.mlp(x)

# # Factory function to create models
# def create_model(model_name='pct', output_channels=66, **kwargs):
#     if model_name == "pct":
#         return SimpleSkeletonModel(feat_dim=256, output_channels=output_channels)
#     raise NotImplementedError()

import jittor as jt
from jittor import nn
from jittor import init
from jittor.contrib import concat
import numpy as np
from math import sqrt

from PCT.networks.cls.pct import Point_Transformer, Point_Transformer2, Point_Transformer_Last, SA_Layer, Local_op, sample_and_group, Point_Transformer_v3, PTCNN
from PCT.misc.ops import knn_point, index_points, square_distance, topk


class Attention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim, "embed_dim must be divisible by num_heads"
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.softmax = nn.Softmax(dim=-1)

    def execute(self, query, key, value):
        B, N_q, C = query.shape; B, N_k, C_k = key.shape
        q = self.q_proj(query).reshape(B, N_q, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(key).reshape(B, N_k, self.num_heads, self.head_dim).permute(0, 2, 3, 1)
        v = self.v_proj(value).reshape(B, N_k, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        attn_scores = jt.matmul(q, k) * (self.head_dim ** -0.5)
        attn_probs = self.softmax(attn_scores)
        attn_probs = self.dropout(attn_probs)
        context = jt.matmul(attn_probs, v).permute(0, 2, 1, 3).reshape(B, N_q, C)
        return self.out_proj(context)


class AdvancedSkeletonModel(nn.Module):
    def __init__(self, feat_dim: int, output_channels: int, num_joints: int = 22):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_joints = num_joints
        
        self.backbone_conv1 = nn.Conv1d(3, 128, kernel_size=1, bias=False)
        self.backbone_bn1 = nn.BatchNorm1d(128)
        self.backbone_conv2 = nn.Conv1d(128, 128, kernel_size=1, bias=False)
        self.backbone_bn2 = nn.BatchNorm1d(128)
        self.backbone_sa1 = SA_Layer(128)
        self.backbone_sa2 = SA_Layer(128)
        self.backbone_sa3 = SA_Layer(128)
        self.backbone_sa4 = SA_Layer(128)
        self.backbone_conv_fuse = nn.Sequential(
            nn.Conv1d(512, feat_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(feat_dim),
            nn.LeakyReLU(scale=0.2)
        )
        self.relu = nn.ReLU()
        
        self.joint_queries = nn.Parameter(jt.zeros((1, self.num_joints, self.feat_dim)))
        init.gauss_(self.joint_queries, 0, 1)
        
        self.attention = Attention(embed_dim=feat_dim, num_heads=8)
        
        self.mlp_head = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 2),
            nn.ReLU(),
            nn.Linear(feat_dim // 2, 3)
        )

    def execute(self, vertices: jt.Var):
        # 移除这行：vertices_t = vertices.transpose(0, 2, 1)
        # 直接使用输入的vertices，因为训练脚本已经转换为[B, 3, N]格式
        B, C, N = vertices.shape
        
        x = self.relu(self.backbone_bn1(self.backbone_conv1(vertices)))
        x = self.relu(self.backbone_bn2(self.backbone_conv2(x)))
        x1 = self.backbone_sa1(x, vertices)
        x2 = self.backbone_sa2(x1, vertices)
        x3 = self.backbone_sa3(x2, vertices)
        x4 = self.backbone_sa4(x3, vertices)
        x_cat = concat((x1, x2, x3, x4), dim=1)
        point_features = self.backbone_conv_fuse(x_cat)  # (B, feat_dim, N)
        
        point_features_t = point_features.transpose(0, 2, 1)  # (B, N, feat_dim)
        queries = self.joint_queries.repeat(B, 1, 1)  # (B, num_joints, feat_dim)
        joint_features = self.attention(queries, point_features_t, point_features_t)  # (B, num_joints, feat_dim)
        
        pred_joints = self.mlp_head(joint_features)  # (B, num_joints, 3)
        return pred_joints.reshape(B, -1)


class PTCNNSkeletonModel_Advanced(nn.Module):
    def __init__(self, feat_dim: int, output_channels: int, num_joints: int = 22):
        super().__init__()
        self.feat_dim = feat_dim  # PTCNN融合后的特征维度（1024）
        self.num_joints = num_joints
        
        self.conv1 = nn.Conv1d(3, 64, 1, bias=False); self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 64, 1, bias=False); self.bn2 = nn.BatchNorm1d(64)
        self.gather0 = Local_op(128, 128); self.sa0 = SA_Layer(128)
        self.gather1 = Local_op(256, 256); self.sa1 = SA_Layer(256)
        self.pt_last = Point_Transformer_Last()
        self.conv_fuse = nn.Sequential(
            nn.Conv1d(1280, self.feat_dim, 1, bias=False),
            nn.BatchNorm1d(self.feat_dim),
            nn.LeakyReLU(scale=0.2),
        )
        self.relu = nn.ReLU()
        
        self.joint_queries = nn.Parameter(jt.zeros((1, self.num_joints, self.feat_dim)))
        init.gauss_(self.joint_queries, 0, 1)
        self.attention = Attention(embed_dim=self.feat_dim, num_heads=8)
        
        self.mlp_head = nn.Sequential(
            nn.Linear(self.feat_dim, self.feat_dim // 2),
            nn.ReLU(),
            nn.Linear(self.feat_dim // 2, 3)
        )

    def execute(self, vertices: jt.Var):
        xyz = vertices.transpose(0, 2, 1)  # (B, N, 3)
        B, _, N = vertices.shape
        
        x = self.relu(self.bn1(self.conv1(vertices)))
        x = self.relu(self.bn2(self.conv2(x)))
        feat = x.permute(0, 2, 1)
        
        new_xyz_1, new_feat_1 = sample_and_group(512, 32, xyz, feat)
        feat0 = self.gather0(new_feat_1)
        feat0 = self.sa0(feat0, new_xyz_1.permute(0, 2, 1))
        
        new_xyz_2, new_feat_2 = sample_and_group(256, 32, new_xyz_1, feat0.permute(0, 2, 1))
        feat1 = self.gather1(new_feat_2)
        feat1 = self.sa1(feat1, new_xyz_2.permute(0, 2, 1))
        
        pt_feat = self.pt_last(feat1, new_xyz_2)
        
        x_fused = concat([pt_feat, feat1], dim=1)
        point_features = self.conv_fuse(x_fused)  # (B, feat_dim, 256)
        
        point_features_t = point_features.transpose(0, 2, 1)  # (B, 256, feat_dim)
        queries = self.joint_queries.repeat(B, 1, 1)  # (B, num_joints, feat_dim)
        joint_features = self.attention(queries, point_features_t, point_features_t)  # (B, num_joints, feat_dim)
        pred_joints = self.mlp_head(joint_features).reshape(B, -1)
        return pred_joints


class PTCNNSkeletonModel_Advanced2(nn.Module):
    def __init__(self, feat_dim: int = 2048, output_channels: int = 66, num_joints: int = 22):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_joints = num_joints
        
        self.conv1 = nn.Conv1d(3, 128, 1, bias=False); self.bn1 = nn.BatchNorm1d(128)
        self.conv2 = nn.Conv1d(128, 128, 1, bias=False); self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, 256, 1, bias=False); self.bn3 = nn.BatchNorm1d(256)
        
        self.conv_residual_proj = nn.Conv1d(128, 256, 1, bias=False)
        self.conv_residual_bn = nn.BatchNorm1d(256)
        
        self.gather0 = Local_op(512, 256); self.sa0 = SA_Layer(256)
        self.gather1 = Local_op(512, 256); self.sa1 = SA_Layer(256)  
        self.gather2 = Local_op(512, 256); self.sa2 = SA_Layer(256)
        
        self.feat_norm0 = nn.LayerNorm(256)
        self.feat_norm1 = nn.LayerNorm(256)
        self.feat_norm2 = nn.LayerNorm(256)
        
        self.pt_last = Point_Transformer_Last()
        
        self.conv_fuse = nn.Sequential(
            nn.Conv1d(1280, self.feat_dim, 1, bias=False),
            nn.BatchNorm1d(self.feat_dim),
            nn.LeakyReLU(scale=0.2),
            nn.Dropout(0.1),
            nn.Conv1d(self.feat_dim, self.feat_dim, 1, bias=False),
            nn.BatchNorm1d(self.feat_dim),
            nn.LeakyReLU(scale=0.2),
        )
        
        self.fuse_residual_proj = nn.Conv1d(1280, self.feat_dim, 1, bias=False)
        self.fuse_residual_bn = nn.BatchNorm1d(self.feat_dim)
        
        self.relu = nn.ReLU()
        
        self.joint_queries = nn.Parameter(jt.zeros((1, self.num_joints, self.feat_dim)))
        init.gauss_(self.joint_queries, 0, 1)
        
        self.attention1 = Attention(embed_dim=self.feat_dim, num_heads=16, dropout=0.1)
        self.attention2 = Attention(embed_dim=self.feat_dim, num_heads=16, dropout=0.1)
        self.attention3 = Attention(embed_dim=self.feat_dim, num_heads=8, dropout=0.1)
        
        self.norm1 = nn.LayerNorm(self.feat_dim)
        self.norm2 = nn.LayerNorm(self.feat_dim)
        self.norm3 = nn.LayerNorm(self.feat_dim)
        
        self.mlp_head = nn.Sequential(
            nn.Linear(self.feat_dim, self.feat_dim),
            nn.BatchNorm1d(self.feat_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(self.feat_dim, self.feat_dim // 2),
            nn.BatchNorm1d(self.feat_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.feat_dim // 2, self.feat_dim // 4),
            nn.BatchNorm1d(self.feat_dim // 4),
            nn.ReLU(),
            nn.Linear(self.feat_dim // 4, 3)
        )
        
        self.mlp_residual_proj1 = nn.Linear(self.feat_dim, self.feat_dim // 2)
        self.mlp_residual_proj2 = nn.Linear(self.feat_dim // 2, self.feat_dim // 4)
        
        self.residual_mlp = nn.Sequential(
            nn.Linear(self.feat_dim, self.feat_dim),
            nn.LayerNorm(self.feat_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.feat_dim, self.feat_dim)
        )
        
        self.final_norm = nn.LayerNorm(self.feat_dim)
        self.gradient_clip_norm = nn.LayerNorm(self.feat_dim)

    def execute(self, vertices: jt.Var):
        xyz = vertices.transpose(0, 2, 1)
        B, _, N = vertices.shape
        
        x1 = self.relu(self.bn1(self.conv1(vertices)))
        x2 = self.relu(self.bn2(self.conv2(x1)))
        x2_residual = x2 + x1
        
        x3 = self.relu(self.bn3(self.conv3(x2_residual)))
        x1_proj = self.conv_residual_bn(self.conv_residual_proj(x1))
        x3_residual = x3 + x1_proj
        
        feat = x3_residual.permute(0, 2, 1)
        
        new_xyz_1, new_feat_1 = sample_and_group(1024, 32, xyz, feat)
        feat0 = self.gather0(new_feat_1)
        feat0 = self.sa0(feat0, new_xyz_1.permute(0, 2, 1))
        feat0 = self.feat_norm0(feat0.permute(0, 2, 1)).permute(0, 2, 1)
        
        new_xyz_2, new_feat_2 = sample_and_group(512, 32, new_xyz_1, feat0.permute(0, 2, 1))
        feat1 = self.gather1(new_feat_2)
        feat1 = self.sa1(feat1, new_xyz_2.permute(0, 2, 1))
        feat1 = self.feat_norm1(feat1.permute(0, 2, 1)).permute(0, 2, 1)
        
        new_xyz_3, new_feat_3 = sample_and_group(256, 32, new_xyz_2, feat1.permute(0, 2, 1))
        feat2 = self.gather2(new_feat_3)
        feat2 = self.sa2(feat2, new_xyz_3.permute(0, 2, 1))
        feat2 = self.feat_norm2(feat2.permute(0, 2, 1)).permute(0, 2, 1)
        
        pt_feat = self.pt_last(feat2, new_xyz_3)
        
        x_fused = concat([pt_feat, feat2], dim=1)
        
        fused_residual = self.fuse_residual_bn(self.fuse_residual_proj(x_fused))
        point_features = self.conv_fuse(x_fused)
        point_features = point_features + fused_residual
        
        point_features_t = point_features.transpose(0, 2, 1)
        queries = self.joint_queries.repeat(B, 1, 1)
        
        joint_features = self.attention1(queries, point_features_t, point_features_t)
        joint_features = self.norm1(joint_features + queries)
        
        joint_features_2 = self.attention2(joint_features, point_features_t, point_features_t)
        joint_features = self.norm2(joint_features_2 + joint_features)
        
        joint_features_3 = self.attention3(joint_features, point_features_t, point_features_t)
        joint_features = self.norm3(joint_features_3 + joint_features)
        
        residual_features = self.residual_mlp(joint_features)
        joint_features = joint_features + residual_features
        joint_features = self.gradient_clip_norm(joint_features)
        
        joint_features = self.final_norm(joint_features)
        
        mlp_out1 = self.mlp_head[0](joint_features)
        mlp_out1 = self.mlp_head[1](mlp_out1.transpose(1, 2)).transpose(1, 2)
        mlp_out1 = self.mlp_head[2](mlp_out1)
        mlp_out1 = self.mlp_head[3](mlp_out1)
        
        mlp_out2 = self.mlp_head[4](mlp_out1)
        mlp_out2 = self.mlp_head[5](mlp_out2.transpose(1, 2)).transpose(1, 2)
        mlp_out2 = self.mlp_head[6](mlp_out2)
        mlp_out2 = self.mlp_head[7](mlp_out2)
        mlp_residual1 = self.mlp_residual_proj1(joint_features)
        mlp_out2 = mlp_out2 + mlp_residual1
        
        mlp_out3 = self.mlp_head[8](mlp_out2)
        mlp_out3 = self.mlp_head[9](mlp_out3.transpose(1, 2)).transpose(1, 2)
        mlp_out3 = self.mlp_head[10](mlp_out3)
        mlp_residual2 = self.mlp_residual_proj2(mlp_out2)
        mlp_out3 = mlp_out3 + mlp_residual2
        
        pred_joints = self.mlp_head[11](mlp_out3).reshape(B, -1)
        return pred_joints


class SimpleSkeletonModel(nn.Module):
    def __init__(self, feat_dim: int, output_channels: int):
        super().__init__()
        self.feat_dim = feat_dim
        self.output_channels = output_channels
        self.transformer = Point_Transformer(output_channels=feat_dim)
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, output_channels),
        )

    def execute(self, vertices: jt.Var):
        x = self.transformer(vertices)
        return self.mlp(x)


class SimpleSkeletonModel2(nn.Module):
    def __init__(self, feat_dim: int, output_channels: int):
        super().__init__()
        self.feat_dim = feat_dim
        self.output_channels = output_channels
        self.transformer = Point_Transformer2(output_channels=feat_dim)
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, output_channels),
        )

    def execute(self, vertices: jt.Var):
        x = self.transformer(vertices)
        return self.mlp(x)


class SimpleSkeletonModel3(nn.Module):
    def __init__(self, feat_dim: int, output_channels: int):
        super().__init__()
        self.feat_dim = feat_dim
        self.output_channels = output_channels
        self.transformer = Point_Transformer_v3(output_channels=feat_dim)
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, output_channels),
        )

    def execute(self, vertices: jt.Var):
        x = self.transformer(vertices)
        return self.mlp(x)


class PTCNNSkeletonModel(nn.Module):
    def __init__(self, feat_dim: int, output_channels: int):
        super().__init__()
        self.feat_dim = feat_dim
        self.output_channels = output_channels
        self.transformer = PTCNN(output_channels=feat_dim)
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, output_channels),
        )

    def execute(self, vertices: jt.Var):
        x = self.transformer(vertices)
        return self.mlp(x)


class SimpleSkeletonModellast(nn.Module):
    def __init__(self, feat_dim: int, output_channels: int):
        super().__init__()
        self.feat_dim = feat_dim
        self.output_channels = output_channels
        self.transformer = Point_Transformer_Last(output_channels=feat_dim)
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, output_channels),
        )

    def execute(self, vertices: jt.Var):
        x = self.transformer(vertices)
        return self.mlp(x)


def create_model(model_name='ptcnn', output_channels=156, model_type='standard', **kwargs):
    num_joints = output_channels // 3
    if model_name == "ptcnn":
        if model_type == 'enhanced':
            return PTCNNSkeletonModel_Advanced(feat_dim=1024, output_channels=output_channels, num_joints=num_joints)
        else:
            return PTCNNSkeletonModel(feat_dim=256, output_channels=output_channels)
    if model_name == "pct":
        if model_type == 'enhanced':
            return AdvancedSkeletonModel(feat_dim=256, output_channels=output_channels, num_joints=num_joints)
        else:
            return SimpleSkeletonModel(feat_dim=256, output_channels=output_channels)
    if model_name == "pct2":
        if model_type == 'enhanced':
            return AdvancedSkeletonModel2(feat_dim=256, output_channels=output_channels, num_joints=num_joints)
        else:
            return SimpleSkeletonModel2(feat_dim=256, output_channels=output_channels)
    if model_name == "pct3":
        if model_type == 'enhanced':
            return AdvancedSkeletonModel3(feat_dim=256, output_channels=output_channels, num_joints=num_joints)
        else:
            return SimpleSkeletonModel3(feat_dim=256, output_channels=output_channels)
    if model_name == "pctlast":
        if model_type == 'enhanced':
            return AdvancedSkeletonModellast(feat_dim=256, output_channels=output_channels, num_joints=num_joints)
        else:
            return SimpleSkeletonModellast(feat_dim=256, output_channels=output_channels)
    if model_name == "adv":
        if model_type == 'enhanced':
            return AdvancedSkeletonModel(feat_dim=256, output_channels=output_channels, num_joints=num_joints)
        else:
            return SimpleSkeletonModel(feat_dim=256, output_channels=output_channels)
    if model_name == "ptcnn_adv":
        if model_type == 'enhanced':
            return PTCNNSkeletonModel_Advanced(feat_dim=1024, output_channels=output_channels, num_joints=num_joints)
        else:
            return PTCNNSkeletonModel(feat_dim=1024, output_channels=output_channels)
    if model_name == "ptcnn_adv2":
        if model_type == 'enhanced':
            return PTCNNSkeletonModel_Advanced2(feat_dim=2048, output_channels=output_channels, num_joints=num_joints)
        else:
            return PTCNNSkeletonModel(feat_dim=1024, output_channels=output_channels)
    raise NotImplementedError(f"Haven't implement the following model: {model_name}")