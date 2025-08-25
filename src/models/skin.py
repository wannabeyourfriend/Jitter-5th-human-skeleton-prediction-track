import jittor as jt
from jittor import nn
from jittor import init
from jittor.contrib import concat
import numpy as np
from math import sqrt

from PCT.networks.cls.pct import Point_Transformer, Point_Transformer2, Point_Transformer_Last, SA_Layer, Local_op, sample_and_group, Point_Transformer_v3, PTCNN
from PCT.misc.ops import knn_point, index_points, square_distance, topk

from .skeleton import Attention  


class MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
        )

    def execute(self, x):
        B = x.shape[0]
        return self.encoder(x.reshape(-1, self.input_dim)).reshape(B, -1, self.output_dim)

class SimpleSkinModel(nn.Module):

    def __init__(self, feat_dim: int, num_joints: int):
        super().__init__()
        self.num_joints = num_joints
        self.feat_dim = feat_dim

        self.pct = Point_Transformer(output_channels=feat_dim)
        self.joint_mlp = MLP(3 + feat_dim, feat_dim)
        self.vertex_mlp = MLP(3 + feat_dim, feat_dim)
        self.relu = nn.ReLU()
    
    def execute(self, vertices: jt.Var, joints: jt.Var):
        # (B, latents)
        shape_latent = self.relu(self.pct(vertices.permute(0, 2, 1)))

        # (B, N, latents)
        vertices_latent = (
            self.vertex_mlp(concat([vertices, shape_latent.unsqueeze(1).repeat(1, vertices.shape[1], 1)], dim=-1))
        )

        # (B, num_joints, latents)
        joints_latent = (
            self.joint_mlp(concat([joints, shape_latent.unsqueeze(1).repeat(1, self.num_joints, 1)], dim=-1))
        )

        # (B, N, num_joints)
        res = nn.softmax(vertices_latent @ joints_latent.permute(0, 2, 1) / sqrt(self.feat_dim), dim=-1)
        # assert not jt.isnan(res).any()

        return res


class PTCNNSkinModel_Advanced(nn.Module):
    def __init__(self, feat_dim: int, num_joints: int):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_joints = num_joints
        
        # 初始特征提取层 - 添加残差连接
        self.conv1 = nn.Conv1d(3, 64, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 64, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(64)
        
        # 残差块用于初始特征提取
        self.residual_conv = nn.Conv1d(3, 64, 1, bias=False)
        self.residual_bn = nn.BatchNorm1d(64)
        
        # Local operations with residual connections
        self.gather0 = Local_op(128, 128)
        self.sa0 = SA_Layer(128)
        self.gather1 = Local_op(256, 256)
        self.sa1 = SA_Layer(256)
        
        # 残差连接层
        self.residual_proj0 = nn.Sequential(
            nn.Conv1d(128, 128, 1, bias=False),
            nn.BatchNorm1d(128)
        )
        self.residual_proj1 = nn.Sequential(
            nn.Conv1d(256, 256, 1, bias=False),
            nn.BatchNorm1d(256)
        )
        
        self.pt_last = Point_Transformer_Last()
        
        # 特征融合层 - 添加Dropout防止过拟合
        self.conv_fuse = nn.Sequential(
            nn.Conv1d(1280, self.feat_dim, 1, bias=False),
            nn.BatchNorm1d(self.feat_dim),
            nn.LeakyReLU(scale=0.2),
            nn.Dropout(0.1)
        )
        
        # 使用LeakyReLU替代ReLU，避免神经元死亡
        self.leaky_relu = nn.LeakyReLU(scale=0.2)
        
        # 关节点编码 - 添加残差连接
        self.joint_pos_embed = nn.Sequential(
            nn.Linear(3, self.feat_dim // 2),
            nn.BatchNorm1d(self.feat_dim // 2),
            nn.LeakyReLU(scale=0.2),
            nn.Dropout(0.1),
            nn.Linear(self.feat_dim // 2, self.feat_dim),
            nn.BatchNorm1d(self.feat_dim)
        )
        
        # 关节点位置的残差投影
        self.joint_residual = nn.Linear(3, self.feat_dim)
        
        # 多头注意力机制 - 减少头数避免过度复杂化
        self.joint_attention = Attention(embed_dim=self.feat_dim, num_heads=8)
        
        # 顶点特征MLP - 添加残差连接和层归一化
        self.vertex_feature_mlp = nn.Sequential(
            nn.Linear(self.feat_dim + 3, self.feat_dim * 2),
            nn.LayerNorm(self.feat_dim * 2),
            nn.LeakyReLU(scale=0.2),
            nn.Dropout(0.1),
            nn.Linear(self.feat_dim * 2, self.feat_dim),
            nn.LayerNorm(self.feat_dim)
        )
        
        # 顶点特征的残差投影
        self.vertex_residual = nn.Linear(self.feat_dim + 3, self.feat_dim)
        
        # 细节增强模块 - 简化结构
        self.detail_enhancer = nn.Sequential(
            nn.Linear(self.feat_dim, self.feat_dim // 4),
            nn.LeakyReLU(scale=0.2),
            nn.Linear(self.feat_dim // 4, self.feat_dim),
            nn.Sigmoid()
        )
        
        # 梯度裁剪参数
        self.gradient_clip_value = 1.0
        
        # 权重初始化
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Xavier初始化，有助于缓解梯度消失"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv1d):
                init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias, 0)
    
    def execute(self, vertices: jt.Var, joints: jt.Var):
        B, N, _ = vertices.shape
        xyz = vertices
        
        # 初始特征提取 - 添加残差连接
        x = vertices.transpose(0, 2, 1)
        
        # 主分支
        x_main = self.leaky_relu(self.bn1(self.conv1(x)))
        x_main = self.leaky_relu(self.bn2(self.conv2(x_main)))
        
        # 残差分支
        x_residual = self.leaky_relu(self.residual_bn(self.residual_conv(x)))
        
        # 残差连接
        feat = (x_main + x_residual).permute(0, 2, 1)  # (B, N, 64)
        
        # 第一层特征提取 - 添加残差连接
        new_xyz_1, new_feat_1 = sample_and_group(512, 32, xyz, feat)
        feat0_main = self.sa0(self.gather0(new_feat_1), new_xyz_1.permute(0, 2, 1))
        
        # 残差连接（如果维度匹配）
        if new_feat_1.shape[3] == 128:  # 确保维度匹配
            feat0_residual = self.residual_proj0(new_feat_1.mean(dim=2).transpose(1, 2))
            feat0 = feat0_main + feat0_residual
        else:
            feat0 = feat0_main
        
        # 第二层特征提取 - 添加残差连接
        new_xyz_2, new_feat_2 = sample_and_group(256, 32, new_xyz_1, feat0.permute(0, 2, 1))
        feat1_main = self.sa1(self.gather1(new_feat_2), new_xyz_2.permute(0, 2, 1))
        
        # 残差连接
        if new_feat_2.shape[3] == 256:
            feat1_residual = self.residual_proj1(new_feat_2.mean(dim=2).transpose(1, 2))
            feat1 = feat1_main + feat1_residual
        else:
            feat1 = feat1_main
        
        # Point Transformer最后一层
        pt_feat = self.pt_last(feat1, new_xyz_2)
        
        # 特征融合
        keypoint_features = self.conv_fuse(concat([pt_feat, feat1], dim=1))
        keypoint_xyz = new_xyz_2
        
        # 特征插值到原始顶点
        sqrdists = square_distance(vertices, keypoint_xyz)
        dist, idx = topk(sqrdists, 3, dim=-1, largest=False)
        dist_recip = 1.0 / (dist + 1e-8)
        norm = jt.sum(dist_recip, dim=2, keepdims=True)
        weight = dist_recip / norm
        interpolated_features = jt.sum(
            index_points(keypoint_features.transpose(0, 2, 1), idx) * weight.view(B, N, 3, 1), 
            dim=2
        )
        
        # 顶点特征处理 - 添加残差连接
        vertex_input = concat([vertices, interpolated_features], dim=-1)
        vertex_features_main = self.vertex_feature_mlp(vertex_input)
        vertex_features_residual = self.vertex_residual(vertex_input)
        vertex_features_raw = vertex_features_main + vertex_features_residual
        
        # 细节增强
        detail_weights = self.detail_enhancer(vertex_features_raw)
        vertex_features = vertex_features_raw * detail_weights + vertex_features_raw
        
        # 关节点特征 - 添加残差连接
        joint_main = self.joint_pos_embed(joints.view(-1, 3)).view(B, -1, self.feat_dim)
        joint_residual = self.joint_residual(joints)
        joint_queries = joint_main + joint_residual
        
        joint_features = self.joint_attention(
            joint_queries, 
            keypoint_features.transpose(0, 2, 1), 
            keypoint_features.transpose(0, 2, 1)
        )
        
        # 计算注意力权重 - 添加温度缩放
        temperature = sqrt(self.feat_dim) * 0.5  # 降低温度，使softmax更平滑
        attn_logits = vertex_features @ joint_features.transpose(0, 2, 1)
        res = nn.softmax(attn_logits / temperature, dim=-1)
        
        return res


class PTCNNSkinModel(nn.Module):
    def __init__(self, feat_dim: int, num_joints: int):
        super().__init__()
        self.num_joints = num_joints
        self.feat_dim = feat_dim
        self.pct = PTCNN(output_channels=feat_dim)
        self.joint_mlp = MLP(3 + feat_dim, feat_dim)
        self.vertex_mlp = MLP(3 + feat_dim, feat_dim)
        self.relu = nn.ReLU()

    def execute(self, vertices: jt.Var, joints: jt.Var):
        shape_latent = self.relu(self.pct(vertices.permute(0, 2, 1)))  # (B, feat_dim)
        
        vertices_latent = self.vertex_mlp(concat([
            vertices, 
            shape_latent.unsqueeze(1).repeat(1, vertices.shape[1], 1)
        ], dim=-1))  # (B, N, feat_dim)
        joints_latent = self.joint_mlp(concat([
            joints, 
            shape_latent.unsqueeze(1).repeat(1, self.num_joints, 1)
        ], dim=-1))  # (B, J, feat_dim)
        
        res = nn.softmax(
            vertices_latent @ joints_latent.permute(0, 2, 1) / sqrt(self.feat_dim), 
            dim=-1
        )
        # assert not jt.isnan(res).any()
        return res


class SimpleSkinModel(nn.Module):
    def __init__(self, feat_dim: int, num_joints: int):
        super().__init__()
        self.num_joints = num_joints
        self.feat_dim = feat_dim
        self.pct = Point_Transformer(output_channels=feat_dim)
        self.joint_mlp = MLP(3 + feat_dim, feat_dim)
        self.vertex_mlp = MLP(3 + feat_dim, feat_dim)
        self.relu = nn.ReLU()

    def execute(self, vertices: jt.Var, joints: jt.Var):
        shape_latent = self.relu(self.pct(vertices.permute(0, 2, 1)))
        vertices_latent = self.vertex_mlp(concat([
            vertices, shape_latent.unsqueeze(1).repeat(1, vertices.shape[1], 1)
        ], dim=-1))
        joints_latent = self.joint_mlp(concat([
            joints, shape_latent.unsqueeze(1).repeat(1, self.num_joints, 1)
        ], dim=-1))
        res = nn.softmax(
            vertices_latent @ joints_latent.permute(0, 2, 1) / sqrt(self.feat_dim), 
            dim=-1
        )
        # assert not jt.isnan(res).any()
        return res


class SimpleSkinModel2(nn.Module):
    def __init__(self, feat_dim: int, num_joints: int):
        super().__init__()
        self.num_joints = num_joints
        self.feat_dim = feat_dim
        self.pct = Point_Transformer2(output_channels=feat_dim)
        self.joint_mlp = MLP(3 + feat_dim, feat_dim)
        self.vertex_mlp = MLP(3 + feat_dim, feat_dim)
        self.relu = nn.ReLU()

    def execute(self, vertices: jt.Var, joints: jt.Var):
        shape_latent = self.relu(self.pct(vertices.permute(0, 2, 1)))
        vertices_latent = self.vertex_mlp(concat([
            vertices, shape_latent.unsqueeze(1).repeat(1, vertices.shape[1], 1)
        ], dim=-1))
        joints_latent = self.joint_mlp(concat([
            joints, shape_latent.unsqueeze(1).repeat(1, self.num_joints, 1)
        ], dim=-1))
        res = nn.softmax(
            vertices_latent @ joints_latent.permute(0, 2, 1) / sqrt(self.feat_dim), 
            dim=-1
        )
        # assert not jt.isnan(res).any()
        return res


class SimpleSkinModel3(nn.Module):
    def __init__(self, feat_dim: int, num_joints: int):
        super().__init__()
        self.num_joints = num_joints
        self.feat_dim = feat_dim
        self.pct = Point_Transformer_v3(output_channels=feat_dim)
        self.joint_mlp = MLP(3 + feat_dim, feat_dim)
        self.vertex_mlp = MLP(3 + feat_dim, feat_dim)
        self.relu = nn.ReLU()

    def execute(self, vertices: jt.Var, joints: jt.Var):
        shape_latent = self.relu(self.pct(vertices.permute(0, 2, 1)))
        vertices_latent = self.vertex_mlp(concat([
            vertices, shape_latent.unsqueeze(1).repeat(1, vertices.shape[1], 1)
        ], dim=-1))
        joints_latent = self.joint_mlp(concat([
            joints, shape_latent.unsqueeze(1).repeat(1, self.num_joints, 1)
        ], dim=-1))
        res = nn.softmax(
            vertices_latent @ joints_latent.permute(0, 2, 1) / sqrt(self.feat_dim), 
            dim=-1
        )
        # assert not jt.isnan(res).any()
        return res


class SimpleSkinModellast(nn.Module):
    def __init__(self, feat_dim: int, num_joints: int):
        super().__init__()
        self.num_joints = num_joints
        self.feat_dim = feat_dim
        self.pct = Point_Transformer_Last(output_channels=feat_dim)
        self.joint_mlp = MLP(3 + feat_dim, feat_dim)
        self.vertex_mlp = MLP(3 + feat_dim, feat_dim)
        self.relu = nn.ReLU()

    def execute(self, vertices: jt.Var, joints: jt.Var):
        shape_latent = self.relu(self.pct(vertices.permute(0, 2, 1)))
        vertices_latent = self.vertex_mlp(concat([
            vertices, shape_latent.unsqueeze(1).repeat(1, vertices.shape[1], 1)
        ], dim=-1))
        joints_latent = self.joint_mlp(concat([
            joints, shape_latent.unsqueeze(1).repeat(1, self.num_joints, 1)
        ], dim=-1))
        res = nn.softmax(
            vertices_latent @ joints_latent.permute(0, 2, 1) / sqrt(self.feat_dim), 
            dim=-1
        )
        # assert not jt.isnan(res).any()
        return res


def create_model(model_name='ptcnn_adv', feat_dim=256, **kwargs):
    if model_name == "ptcnn":
        return PTCNNSkinModel(feat_dim=feat_dim, num_joints=52)
    if model_name == "pct":
        return SimpleSkinModel(feat_dim=feat_dim, num_joints=52)
    if model_name == "pct2":
        return SimpleSkinModel2(feat_dim=feat_dim, num_joints=52)
    if model_name == "pct3":
        return SimpleSkinModel3(feat_dim=feat_dim, num_joints=52)
    if model_name == "pctlast":
        return SimpleSkinModellast(feat_dim=feat_dim, num_joints=52)
    if model_name == "ptcnn_adv":
        return PTCNNSkinModel_Advanced(feat_dim=1024, num_joints=52)
    raise NotImplementedError(f"Have not implemented model: {model_name}")