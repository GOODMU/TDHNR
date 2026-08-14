import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from Hypers import *
import math
from layers import *
from Preprocessing import *

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class DenseAtt(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DenseAtt, self).__init__()
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.fc(x)

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, input_dim, output_dim, dropout):
        super(MultiHeadAttention, self).__init__()
        self.num_heads = num_heads
        self.head_dim = output_dim // num_heads
        self.output_dim = output_dim

        # 定义线性投影层
        self.q_linear = nn.Linear(input_dim, output_dim)
        self.k_linear = nn.Linear(input_dim, output_dim)
        self.v_linear = nn.Linear(input_dim, output_dim)
        self.out_proj = nn.Linear(output_dim, output_dim)

        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(self, query, key, value, mask=None):
        batch_size, seq_len_q, _ = query.size()
        batch_size, seq_len_k, _ = key.size()
        batch_size, seq_len_v, _ = value.size()

        # 线性投影
        q = self.q_linear(query)
        k = self.k_linear(key)
        v = self.v_linear(value)

        # 分割头
        q = q.view(batch_size, seq_len_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len_v, self.num_heads, self.head_dim).transpose(1, 2)

        # 计算注意力得分
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, Lq, Lk]

        # 应用掩码
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1) == 0, -1e9)

        # 应用softmax获取注意力权重
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 加权求和
        context = torch.matmul(attn_weights, v)  # [B, H, Lq, head_dim]

        # 重新组合多头
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len_q, self.output_dim)

        # 最终线性投影
        output = self.out_proj(context)

        return output

def get_doc_encoder(title_word_embedding_matrix):
    class DocEncoder(nn.Module):
        def __init__(self, title_word_embedding_matrix):
            super(DocEncoder, self).__init__()
            self.dropout = nn.Dropout(0.2)
            self.title_embedding = nn.Embedding.from_pretrained(torch.from_numpy(title_word_embedding_matrix).float())
            # 多尺度CNN层
            self.cnn_layers = nn.ModuleList([
                nn.Conv1d(300, 100, kernel_size=1, padding=0),  # 单词语义
                nn.Conv1d(300, 100, kernel_size=3, padding=1),  # 短语语义
                nn.Conv1d(300, 100, kernel_size=5, padding=2),  # 句子语义
                nn.Conv1d(300, 100, kernel_size=7, padding=3),  # 段落语义
            ])
            # 自注意力层
            self.self_attention = MultiHeadAttention(
                num_heads=20,
                input_dim=400,
                output_dim=400,
                dropout=0.2
            )
            # 注意力池化层
            self.attention = nn.Sequential(
                nn.Linear(400, 128),
                nn.Tanh(),
                nn.Linear(128, 1)
            )
            # Co-attention层
            self.co_attention = MultiHeadAttention(
                num_heads=20,
                input_dim=400,
                output_dim=400,
                dropout=0.2
            )
            # 融合门控机制（可学习，与论文公式一致）
            self.fusion_gate = nn.Sequential(
                nn.Linear(800, 400),
                nn.Sigmoid()
            )
            self.fusion_gate_clicked = nn.Sequential(
                nn.Linear(800, 400),
                nn.Sigmoid()
            )
            self.fusion_gate_candidate = nn.Sequential(
                nn.Linear(800, 400),
                nn.Sigmoid()
            )
        def forward(self, clicked_news_input, candidate_news_input):
            # 处理点击新闻（原逻辑完全不变）
            clicked_news_input = clicked_news_input.long()
            if clicked_news_input.numel() == 0:
                clicked_news_vec = torch.zeros((clicked_news_input.size(0), MAX_TITLE + 2, 400),
                                               device=clicked_news_input.device)
            else:
                clicked_title_input = clicked_news_input[:, :, :MAX_TITLE]
                B_clicked, N_clicked, L_clicked = clicked_title_input.size()
                clicked_title_input_flat = clicked_title_input.view(-1, L_clicked)
                clicked_title_vecs_flat = self.title_embedding(clicked_title_input_flat)
                clicked_dropped_vecs = self.dropout(clicked_title_vecs_flat)
                clicked_cnn_input = clicked_dropped_vecs.transpose(1, 2)
                conv_outputs = []
                for conv in self.cnn_layers:
                    conv_out = torch.relu(conv(clicked_cnn_input))
                    conv_outputs.append(conv_out)
                clicked_cnn_features = torch.cat(conv_outputs, dim=1)
                clicked_cnn_features = clicked_cnn_features.transpose(1, 2)
                clicked_self_attn = self.self_attention(clicked_cnn_features,  clicked_cnn_features,clicked_cnn_features)
                attn_weights = torch.softmax(self.attention(clicked_self_attn), dim=1)
                clicked_news_vec_flat = torch.sum(clicked_self_attn * attn_weights, dim=1)
                clicked_news_vec = clicked_news_vec_flat.view(B_clicked, N_clicked, -1)

            # 处理候选新闻（原逻辑完全不变）
            candidate_news_input = candidate_news_input.long()
            if candidate_news_input.numel() == 0:
                candidate_news_vec = torch.zeros((candidate_news_input.size(0), MAX_TITLE + 2, 400),
                                                 device=candidate_news_input.device)
            else:
                candidate_title_input = candidate_news_input[:, :, :MAX_TITLE]
                B_candidate, N_candidate, L_candidate = candidate_title_input.size()
                candidate_title_input_flat = candidate_title_input.view(-1, L_candidate)
                candidate_title_vecs_flat = self.title_embedding(candidate_title_input_flat)
                candidate_dropped_vecs = self.dropout(candidate_title_vecs_flat)
                candidate_cnn_input = candidate_dropped_vecs.transpose(1, 2)
                conv_outputs = []
                for conv in self.cnn_layers:
                    conv_out = torch.relu(conv(candidate_cnn_input))
                    conv_outputs.append(conv_out)
                candidate_cnn_features = torch.cat(conv_outputs, dim=1)
                candidate_cnn_features = candidate_cnn_features.transpose(1, 2)
                candidate_self_attn = self.self_attention(candidate_cnn_features,  candidate_cnn_features,candidate_cnn_features)
                attn_weights = torch.softmax(self.attention(candidate_self_attn), dim=1)
                candidate_news_vec_flat = torch.sum(candidate_self_attn * attn_weights, dim=1)
                candidate_news_vec = candidate_news_vec_flat.view(B_candidate, N_candidate, -1)

            # 逐候选 co-attention，避免候选间互相 attend
            co_clicked_list = []
            co_candidate_list = []
            for i in range(candidate_news_vec.size(1)):
                cand_i = candidate_news_vec[:, i:i + 1, :]
                clicked_to_candidate = self.co_attention(clicked_news_vec, cand_i, cand_i)
                candidate_to_clicked = self.co_attention(cand_i, clicked_news_vec, clicked_news_vec)
                # 可学习门控：g = σ(W_g [original; co-attended] + b_g)
                g_clicked = self.fusion_gate_clicked(
                    torch.cat([clicked_news_vec, clicked_to_candidate], dim=-1))
                g_candidate = self.fusion_gate_candidate(
                    torch.cat([cand_i, candidate_to_clicked], dim=-1))
                co_clicked_list.append(
                    g_clicked * clicked_to_candidate + (1 - g_clicked) * clicked_news_vec)
                co_candidate_list.append(
                    g_candidate * candidate_to_clicked + (1 - g_candidate) * cand_i)

            co_clicked_per_cand = torch.stack(co_clicked_list, dim=1)
            co_candidate_news_vec = torch.cat(co_candidate_list, dim=1)
            return co_clicked_per_cand, co_candidate_news_vec
    return DocEncoder(title_word_embedding_matrix)
# def get_doc_encoder(title_word_embedding_matrix):
#     class DocEncoder(nn.Module):
#         def __init__(self, title_word_embedding_matrix):
#             super(DocEncoder, self).__init__()
#             self.dropout = nn.Dropout(0.2)
#             self.title_embedding = nn.Embedding.from_pretrained(torch.from_numpy(title_word_embedding_matrix).float())
#             # self.dense = nn.Linear(100, 400)
#             #self.MultiHeadAttention = MultiHeadAttention(20, 300, 1, 20).to(device)
#             # 多尺度CNN层
#             self.cnn_layers = nn.ModuleList([
#                 nn.Conv1d(300, 100, kernel_size=1, padding=0),  # 单词语义
#                 nn.Conv1d(300, 100, kernel_size=3, padding=1),  # 短语语义
#                 nn.Conv1d(300, 100, kernel_size=5, padding=2),  # 句子语义
#                 nn.Conv1d(300, 100, kernel_size=7, padding=3),  # 段落语义
#             ])
#             # 自注意力层
#             self.self_attention = MultiHeadAttention(
#                 num_heads=20,
#                 input_dim=400,
#                 output_dim=400,
#                 dropout=0.2
#             )
#             # 注意力池化层
#             self.attention = nn.Sequential(
#                 nn.Linear(400, 128),
#                 nn.Tanh(),
#                 nn.Linear(128, 1)
#             )
#             # Co-attention层
#             self.co_attention = MultiHeadAttention(
#                 num_heads=20,
#                 input_dim=400,
#                 output_dim=400,
#                 dropout=0.2
#             )
#             # 融合门控机制
#             self.fusion_gate = nn.Sequential(
#                 nn.Linear(800, 400),  # 输入是原始特征和co-attention特征的拼接
#                 nn.Sigmoid()
#             )
#         def forward(self, clicked_news_input, candidate_news_input):
#             # 处理点击新闻
#             clicked_news_input = clicked_news_input.long()
#             if clicked_news_input.numel() == 0:
#                 clicked_news_vec = torch.zeros((clicked_news_input.size(0), MAX_TITLE + 2, 400),
#                                                device=clicked_news_input.device)
#             else:
#                 # 输入处理
#                 clicked_title_input = clicked_news_input[:, :, :MAX_TITLE]
#                 B_clicked, N_clicked, L_clicked = clicked_title_input.size()
#                 clicked_title_input_flat = clicked_title_input.view(-1, L_clicked)
#
#                 # 嵌入层
#                 clicked_title_vecs_flat = self.title_embedding(clicked_title_input_flat)  # [B*N, L, 300]
#                 clicked_dropped_vecs = self.dropout(clicked_title_vecs_flat)
#
#                 # 调整维度以适应CNN输入 [B*N, 300, L]
#                 clicked_cnn_input = clicked_dropped_vecs.transpose(1, 2)
#                 # 多尺度CNN
#                 conv_outputs = []
#                 for conv in self.cnn_layers:
#                     conv_out = torch.relu(conv(clicked_cnn_input))  # [B*N, filters, L]
#                     conv_outputs.append(conv_out)
#                 # 拼接多尺度特征
#                 clicked_cnn_features = torch.cat(conv_outputs, dim=1)  # [B*N, total_filters, L]
#                 clicked_cnn_features = clicked_cnn_features.transpose(1, 2)  # [B*N, L, total_filters]
#
#                 # 自注意力机制增强上下文理解
#                 clicked_self_attn = self.self_attention(clicked_cnn_features,  clicked_cnn_features,clicked_cnn_features)  # [B*N, L, 400]
#
#                 # 注意力池化：为每个词分配权重
#                 attn_weights = torch.softmax(self.attention(clicked_self_attn), dim=1)  # [B*N, L, 1]
#                 clicked_news_vec_flat = torch.sum(clicked_self_attn * attn_weights, dim=1)  # [B*N, 400]
#
#                 # 恢复形状
#                 clicked_news_vec = clicked_news_vec_flat.view(B_clicked, N_clicked, -1)  # [B, N, 400]
#
#             # 处理候选新闻
#             candidate_news_input = candidate_news_input.long()
#             if candidate_news_input.numel() == 0:
#                 candidate_news_vec = torch.zeros((candidate_news_input.size(0), MAX_TITLE + 2, 400),
#                                                  device=candidate_news_input.device)
#             else:
#                 candidate_title_input = candidate_news_input[:, :, :MAX_TITLE]
#                 B_candidate, N_candidate, L_candidate = candidate_title_input.size()
#                 candidate_title_input_flat = candidate_title_input.view(-1, L_candidate)
#
#                 candidate_title_vecs_flat = self.title_embedding(candidate_title_input_flat)
#                 candidate_dropped_vecs = self.dropout(candidate_title_vecs_flat)
#
#                 candidate_cnn_input = candidate_dropped_vecs.transpose(1, 2)
#
#                 conv_outputs = []
#                 for conv in self.cnn_layers:
#                     conv_out = torch.relu(conv(candidate_cnn_input))
#                     conv_outputs.append(conv_out)
#
#                 candidate_cnn_features = torch.cat(conv_outputs, dim=1)
#                 candidate_cnn_features = candidate_cnn_features.transpose(1, 2)
#
#                 candidate_self_attn = self.self_attention(candidate_cnn_features,  candidate_cnn_features,candidate_cnn_features)
#
#                 attn_weights = torch.softmax(self.attention(candidate_self_attn), dim=1)
#                 candidate_news_vec_flat = torch.sum(candidate_self_attn * attn_weights, dim=1)
#
#                 candidate_news_vec = candidate_news_vec_flat.view(B_candidate, N_candidate, -1)
#
#             # 增强型co-attention机制
#             # 1. 双向注意力
#             clicked_to_candidate = self.co_attention(clicked_news_vec, candidate_news_vec, candidate_news_vec)
#             candidate_to_clicked = self.co_attention(candidate_news_vec, clicked_news_vec, clicked_news_vec)
#
#             # 2. 融合原始表示和co-attention结果
#             co_clicked_news_vec = self.fusion_gate(
#                 torch.cat([clicked_news_vec, clicked_to_candidate], dim=-1)
#             ) * clicked_to_candidate + (1 - self.fusion_gate(
#                 torch.cat([clicked_news_vec, clicked_to_candidate], dim=-1)
#             )) * clicked_news_vec
#
#             co_candidate_news_vec = self.fusion_gate(
#                 torch.cat([candidate_news_vec, candidate_to_clicked], dim=-1)
#             ) * candidate_to_clicked + (1 - self.fusion_gate(
#                 torch.cat([candidate_news_vec, candidate_to_clicked], dim=-1)
#             )) * candidate_news_vec
#
#             return co_clicked_news_vec, co_candidate_news_vec
#     return DocEncoder(title_word_embedding_matrix)
    #         sentence_input = sentence_input.long()
    #
    #         # 检查输入是否为空
    #         if sentence_input.numel() == 0:
    #             # 返回一个空张量，保持与预期输出相同的维度
    #             return torch.zeros((sentence_input.size(0), MAX_TITLE + 2, 400), device=sentence_input.device)
    #
    #         title_input = sentence_input[:,:, :MAX_TITLE] # Shape: (bs,max_click MAX_TITLE)
    #         B, N, L = title_input.size()
    #         title_input_flat = title_input.view(-1, L)  # [B*N, L]
    #         # 嵌入层
    #         title_vecs_flat = self.title_embedding(title_input_flat)  # [batch_part, L, 300]
    #         # Dropout
    #         droped_vecs = self.dropout(title_vecs_flat)
    #         # 注意力层
    #         word_rep_flat = self.MultiHeadAttention(droped_vecs, droped_vecs, droped_vecs)  # [batch_part, L, 400]
    #         word_rep_flat = self.dropout(word_rep_flat)
    #         # 恢复形状
    #         word_rep = word_rep_flat.view(B, N, L, -1)  # [B, N, L, 400]
    #         # 平均池化得到新闻向量
    #         news_vec = word_rep.mean(dim=2)  # [B, N, 400]
    #         return news_vec
    # return DocEncoder(title_word_embedding_matrix)

class DenseAtt(nn.Module):
    """CAUM 风格：对 [node; candidate] 打注意力分数。"""
    def __init__(self, in_dim=800):
        super(DenseAtt, self).__init__()
        self.fc1 = nn.Linear(in_dim, 400)
        self.fc2 = nn.Linear(400, 256)
        self.fc3 = nn.Linear(256, 1)

    def forward(self, x):
        # x: [B, N, in_dim]
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)


class HDSODEModel(nn.Module):
    def __init__(self, input_size, n_hid, output_size, step, dropout, layer1_num, layer2_num):
        super(HDSODEModel, self).__init__()
        self.dropout = dropout
        self.step = step
        self.GAT = nn.ModuleList()
        self.GAT.append(HDSODELayer(input_size, n_hid, self.dropout, transfer=False, layer1_num=layer1_num, layer2_num=layer2_num))
        for i in range(self.step-2):
            self.GAT.append(HDSODELayer(n_hid, n_hid, self.dropout, transfer=True, layer1_num=layer1_num, layer2_num=layer2_num))
        self.GAT.append(HDSODELayer(n_hid, output_size, self.dropout, transfer=True, layer1_num=layer1_num, layer2_num=layer2_num))
        self.output_bias = nn.Parameter(torch.zeros(output_size)+ 0.5)
    def forward(self, x, adj, H, Dv, De, alpha_v, alpha_e, news_weights):
        residual = x
        Xv = x
        for layer in self.GAT:
            Xv, Xe = layer(Xv, adj, H, Dv, De, alpha_v, alpha_e, news_weights)
            Xv = F.dropout(Xv, self.dropout, training=self.training)
            Xv = Xv + 0.5 * residual
        Xv = Xv + self.output_bias
        return Xv
    def get_user_repr(self, x, adj, H, Dv, De, alpha_v, alpha_e, news_weights):
        """返回池化后的用户表示向量，用于跨窗口融合"""
        Xv = self.forward(x, adj, H, Dv, De, alpha_v, alpha_e, news_weights)
        return Xv.mean(dim=1)  # [batch_size, 400]

class InterModel(nn.Module):
    def __init__(self, layer_num=2):
        super(InterModel, self).__init__()
        self.HDSODEModel = HDSODEModel(400, 400, 400, 2, dropout=0.2, layer1_num=2, layer2_num=2).to(device)
        self.dense_att = DenseAtt(in_dim=800)

    def forward(self, cand_vec_input, user_vecs_input, adj, H, Dv, De, news_weights):
        can_vec = F.dropout(cand_vec_input, 0.2, training=self.training)
        user_vecs = F.dropout(user_vecs_input, 0.2, training=self.training)
        batch_size = user_vecs.size(0)
        user_vecs = user_vecs.view(batch_size, -1, 400)
        can_vec = can_vec.view(batch_size, -1, 400)
        user_vecs_final = self.HDSODEModel(user_vecs, adj, H, Dv, De, 0.1, 0.85, news_weights)
        # 历史节点（点击/主题/子主题），排除候选节点，避免自泄漏
        n_cand = can_vec.size(1)
        n_nodes = user_vecs_final.size(1)
        if n_cand > 0 and n_nodes > n_cand:
            history_nodes = user_vecs_final[:, : n_nodes - n_cand, :]
        else:
            history_nodes = user_vecs_final
        # CAUM DenseAtt：每个候选用自身条件注意力池化出 user_repr，再点积打分
        scores = []
        user_reprs = []
        for c in range(n_cand):
            cand_c = can_vec[:, c, :]  # [B, 400]
            cand_exp = cand_c.unsqueeze(1).expand_as(history_nodes)
            att_in = torch.cat([history_nodes, cand_exp], dim=-1)  # [B, N, 800]
            att = torch.softmax(self.dense_att(att_in), dim=1)  # [B, N, 1]
            user_c = (history_nodes * att).sum(dim=1)  # [B, 400]
            scores.append((user_c * cand_c).sum(dim=-1, keepdim=True))
            user_reprs.append(user_c)
        score = torch.cat(scores, dim=1)  # [B, N_cand]
        user_repr = torch.stack(user_reprs, dim=1).mean(dim=1)
        return score, user_repr, can_vec.squeeze(1)

def get_inter_model(layer_num=2):
    return InterModel(layer_num)

# 定义时间分布生成器
class TimeDistributed(nn.Module):
    def __init__(self, module):
        super(TimeDistributed, self).__init__()
        self.module = module

    def forward(self, x):
        # x 的形状为 (batch_size, time_steps, ...)
        batch_size = x.size(0)
        time_steps = x.size(1)
        
        # 将时间步维度合并到批次维度
        x_reshape = x.contiguous().view(-1, *x.size()[2:])
        
        # 应用指定的层
        y = self.module(x_reshape)
        
        # 恢复时间步维度
        return y.view(batch_size, time_steps, *y.size()[1:])

class TopicEmbedding(nn.Module):
    def __init__(self, n_topics, n_subtopics, embedding_dim=400):
        super(TopicEmbedding, self).__init__()
        self.topic_embedding = nn.Embedding(n_topics, embedding_dim)
        self.subtopic_embedding = nn.Embedding(n_subtopics, embedding_dim)
        self.linear_c = nn.Linear(embedding_dim, embedding_dim)
        self.linear_s = nn.Linear(embedding_dim, embedding_dim)
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, topic_input, subtopic_input):
        topic_emb = self.topic_embedding(topic_input)
        subtopic_emb = self.subtopic_embedding(subtopic_input)
        topic_emb = self.dropout(topic_emb)
        subtopic_emb = self.dropout(subtopic_emb)
        c = torch.relu(self.linear_c(topic_emb))
        s = torch.relu(self.linear_s(subtopic_emb))
        return c, s


class PopularityGate(nn.Module):
    """对齐 PPSR GateNetwork / TCCM activity_gater：相关性分与流行度分门控融合。"""
    def __init__(self, d_model=400, n_pop=5, pop_dim=100):
        super(PopularityGate, self).__init__()
        self.pop_emb = nn.Embedding(n_pop, pop_dim)
        self.pop_fc = nn.Sequential(
            nn.Linear(pop_dim, pop_dim),
            nn.ReLU(),
            nn.Linear(pop_dim, 1),
        )
        self.gate = nn.Linear(d_model, 1)

    def forward(self, user_repr, scores_rel, pop_ids):
        """
        user_repr: [B, d]
        scores_rel: [B, N]
        pop_ids: [B, N] long
        """
        pop_h = F.relu(self.pop_emb(pop_ids))
        scores_pop = self.pop_fc(pop_h).squeeze(-1)  # [B, N]
        w = torch.sigmoid(self.gate(user_repr))  # [B, 1]
        return w * scores_rel + (1.0 - w) * scores_pop


def create_model(title_word_embedding_matrix, layer_num):
    news_encoder = get_doc_encoder(title_word_embedding_matrix)
    inter_model = get_inter_model(layer_num)

    class CustomModel(nn.Module):
        def __init__(self, news_encoder, inter_model):
            super(CustomModel, self).__init__()
            self.news_encoder = news_encoder
            self.inter_model = inter_model
            self.popularity_gate = None
            if USE_POPULARITY_GATE:
                self.popularity_gate = PopularityGate(
                    d_model=400, n_pop=N_POP_BUCKETS, pop_dim=POPULARITY_DIM)

        def forward(self, candidate_vec, user_graph_input, adj, H, Dv, De, news_weights,
                    pop_ids=None):
            if user_graph_input.dim() == 2:
                user_graph_input = user_graph_input.unsqueeze(0)
            if candidate_vec.dim() == 2:
                candidate_vec = candidate_vec.unsqueeze(1)

            batch_size = user_graph_input.size(0)
            score, user_repr, can_repr = self.inter_model(
                candidate_vec, user_graph_input, adj, H, Dv, De, news_weights)
            score = score.view(batch_size, -1)
            if self.popularity_gate is not None and pop_ids is not None:
                score = self.popularity_gate(user_repr, score, pop_ids)
            return score, user_repr, can_repr

    model = CustomModel(news_encoder, inter_model)
    return model, news_encoder, inter_model