import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
import matplotlib.pyplot as plt
import numpy as np
import os


class ScaledDotProductAttention_hyper(nn.Module):
    def __init__(self, temperature, dropout):
        super().__init__()
        self.temperature = temperature
        self.dropout = dropout

    def forward(self, q, k, v, idx,mask):
        attn = torch.matmul(q / self.temperature, k.transpose(1, 2))  # q:[batch_size, n_edge, out_features],K:[batch_size, n_node, out_features]
        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)  # mask:[batch_size, n_edge, n_node]
        att_softmax = F.softmax(attn, dim=-1)
        attn = F.dropout(att_softmax, self.dropout, training=self.training)
        output = torch.matmul(attn, v)
        # # 可视化特征分布
        # fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        # axes[0, 0].hist(q.flatten().detach().clone().cpu().numpy(), bins=50)
        # axes[0, 0].set_title('Input q Distribution')
        #
        # axes[0, 1].hist(att_softmax.flatten().detach().clone().cpu().numpy(), bins=50)
        # axes[0, 1].set_title('Attention Weights Distribution')
        #
        # axes[1, 0].hist(v.flatten().detach().clone().cpu().numpy(), bins=50)
        # axes[1, 0].set_title('Input v Distribution')
        #
        # axes[1, 1].hist(output.flatten().detach().clone().cpu().numpy(), bins=50)
        # axes[1, 1].set_title('Output Distribution')
        #
        # plt.tight_layout()
        # plt.savefig(f'feature_distribution_{idx}.png', dpi=300, bbox_inches='tight')
        # plt.close()
        return output


class HDSODELayer(nn.Module):
    def __init__(self, in_features, out_features, dropout, transfer,layer1_num, layer2_num):
        super(HDSODELayer, self).__init__()
        # 控制扩散模型部分参数
        self.leakyrelu = nn.LeakyReLU(0.2)
        self.bv = nn.Parameter(torch.zeros(size=(out_features,)))
        self.be = nn.Parameter(torch.zeros(size=(out_features,)))
        self.activation = self.leakyrelu
        self.Wv = nn.Linear(out_features, out_features)
        self.We = nn.Linear(out_features, out_features)

        # 线性注意力部分参数
        self.in_features = in_features
        self.out_features = out_features
        self.transfer = transfer
        self.layer1_num = layer1_num
        self.layer2_num = layer2_num

        if self.transfer:
            self.weight = nn.Parameter(torch.Tensor(self.in_features, self.out_features))
        else:
            self.register_parameter('weight', None)
        self.weight2 = nn.Parameter(torch.Tensor(self.in_features, self.out_features))
        self.weight3 = nn.Parameter(torch.Tensor(self.out_features, self.out_features))
        self.word_context = nn.Embedding(1, self.out_features)

        self.attention1 = ScaledDotProductAttention_hyper(self.out_features ** 0.5, dropout)
        self.attention2 = ScaledDotProductAttention_hyper(self.out_features ** 0.5, dropout)
        self.linear1 = nn.Linear(400, 400)
        self.linear2 = nn.Linear(1, 400)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj, H, Dv, De, alpha_v, alpha_e,news_weights):
        # 线性变换
        x = self.linear1(x)  # [batch_size, N, 400]
        x_att = x.matmul(self.weight2)  # [batch_size, N, 400]

        if self.transfer:
            x = x.matmul(self.weight)  # [batch_size, N, 400]

        # 获取边的数量和节点数量
        n_edge = adj.shape[1]  # number of edge
        n_node = x.shape[1]  # number of nodes
        batch_size = x.shape[0]

        # 添加小的扰动以避免奇异矩阵
        eps = 1e-6
        eye_n_node = torch.eye(n_node, device=Dv.device).unsqueeze(0).repeat(batch_size, 1, 1)
        eye_n_edge = torch.eye(n_edge, device=De.device).unsqueeze(0).repeat(batch_size, 1, 1)
        Dv = Dv + eps * eye_n_node
        De = De + eps * eye_n_edge

        # 计算权重矩阵
        Dv_inv = torch.linalg.pinv(Dv)  # [batch_size, n_node, n_node]
        De_inv = torch.linalg.pinv(De)  # [batch_size, n_edge, n_edge]
        W_ve = torch.bmm(Dv_inv, H.transpose(1, 2))  # [batch_size, n_node, n_edge]
        W_ev = torch.bmm(De_inv, H)  # [batch_size, n_edge, n_node]

        # 从节点聚合得到超边表示 [batch_size, n_edge, 400]
        edge = torch.bmm(De_inv, torch.bmm(H, x))

        # 生成查询向量
        q1 = self.word_context.weight[0:].view(1, 1, -1).repeat(batch_size, n_edge, 1) \
            .view(batch_size, n_edge, self.out_features)  # [batch_size, n_edge, 400]
        # 初始化节点和边的表示
        node = x  # [batch_size, n_node, 400]
        edge = edge  # [batch_size, n_edge, 400]
        for _ in range(self.layer1_num):
            # 计算边的表示
            edge = self.attention1(q1, x_att, node, 1, mask=adj)  # [batch_size, n_edge, 400]
            edge = self.dropout(edge)
            edge_att = edge.matmul(self.weight3)  # [batch_size, n_edge, 400]

            # 计算节点的表示
            node = self.attention2(x_att, edge_att, edge, 2, mask=adj.transpose(1, 2))  # [batch_size, N, 400]
            node = self.dropout(node)

        # 初始化节点和边的表示
        X = node  # [batch_size, n_node, 400]
        E = edge  # [batch_size, n_edge, 400]

        # 多层扩散过程
        for i in range(self.layer2_num):
            # 控制步
            if i % 2 == 0:  # 每隔两层更新一次控制步
                # 节点更新
                X = X + self.activation(self.Wv(X) + self.bv)
                # 边更新
                E = E + self.activation(self.We(E) + self.be)

                # Dropout
                X = self.dropout(X)
                E = self.dropout(E)

            # 扩散更新
            batch_size, n_node, _ = X.shape
            # 扩展为 [batch_size, n_node, 1] 以进行广播
            x_expanded = news_weights.unsqueeze(-1)
            x_expanded = self.linear2(x_expanded)
            newX = X - alpha_v * (X - torch.bmm(W_ve, E)) * x_expanded
            newE = E - alpha_e * (E - torch.bmm(W_ev, X))

        X = newX
        E = newE

        return X, E

