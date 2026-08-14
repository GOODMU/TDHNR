import os
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import nltk
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from new_data_gegeration_test import *
from torch.optim.lr_scheduler import ReduceLROnPlateau

# 避免内存碎片化
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

from Hypers import *
from Utils import *
from Preprocessing import *
from Generator import *
from Models import *

try:
    # 尝试加载 NLTK 数据
    nltk.data.find('/data/llc/home/lic/nltk_data/tokenizers/punkt_tab')
except LookupError:
    # 如果找不到数据，则下载它
    nltk.download('punkt_tab')
# 使用 word_tokenize
from nltk.tokenize import word_tokenize

data_root_path='/data/lc'
data_root_path_popularity = '/data/llc'
data_root_path_train = '/data/lc/MINDsmall_train'
data_root_path_test = '/data/lc/MINDsmall_dev'
embedding_path = '/data/lc'

news,news_index,category_dict,subcategory_dict,word_dict,content_dict,entity_dict,n_topic, n_subtopic = read_news(data_root_path)
news_info,news_vert,news_subvert=get_doc_input(news,news_index,category_dict,subcategory_dict,word_dict,content_dict,entity_dict)
# 读取news_title到tokenID的映射
global_news_dict = {}  # {news_id: title_token_ids}
for _news_tsv in (data_root_path_train + '/news.tsv', data_root_path_test + '/news.tsv'):
    with open(_news_tsv) as f:
        for line in f:
            cols = line.strip('\n').split('\t')
            if len(cols) < 4:
                continue
            news_id = cols[0]
            if news_id in global_news_dict:
                continue
            title = cols[3]
            tokens = word_tokenize(title.lower())
            token_ids = [word_dict.get(w, 0) for w in tokens[:MAX_TITLE]]
            token_ids += [0] * (MAX_TITLE - len(token_ids))
            global_news_dict[news_id] = token_ids

title_word_embedding_matrix, have_word = load_matrix(embedding_path,word_dict)

test_time_window_size = 3600 * 23 # 时间窗大小为 1/4 天
test_slide_step = 3600 * 24  # 滑动步长为3小时
# 生成test时间窗口数据
config_test = {
      'day':3600 * 24,
      'data_root_path':data_root_path_test,
      'popularity_path': data_root_path_popularity,
      'behaviors_file': 'behaviors.tsv',
}
dg=DataGeneration(config_test,news_index)
uc = UserContent(dg,news_vert,news_subvert)
news_publish_time_array = dg.news_publish_time
if os.path.exists('val_time_windows_caum.pkl'):
    val_time_windows = uc.load_saved_time_windows('val_time_windows_caum.pkl')
else:
    val_time_windows=uc.load_user_data_by_time_window(test_time_window_size, test_slide_step)
    uc.save_time_windows(val_time_windows, 'val_time_windows_caum.pkl')
print('时间窗数据加载完成')
n_users = len(val_time_windows[0]['active_users']) if val_time_windows else 0
print(f'测试时间窗数: {len(val_time_windows)}, 活跃用户数: {n_users}')

_beh_paths = [
    os.path.join(data_root_path_train, 'behaviors.tsv'),
    os.path.join(data_root_path_test, 'behaviors.tsv'),
]
news_pop_buckets = build_news_pop_buckets(_beh_paths, n_pop=N_POP_BUCKETS) if USE_POPULARITY_GATE else {}
set_global_news_ctr(build_news_ctr_map(_beh_paths))
print(f'流行度门控={USE_POPULARITY_GATE}, 分桶新闻数={len(news_pop_buckets)}')

criterion = nn.BCEWithLogitsLoss()
model, news_encoder, inter_model, = create_model(title_word_embedding_matrix, 2)
model.to(device)

global_topics = set(news_vert.values())
global_subtopics = set(news_subvert.values())
topic_to_idx = {t: idx for idx, t in enumerate(global_topics)}
subtopic_to_idx = {s: idx for idx, s in enumerate(global_subtopics)}
topic_embedding = TopicEmbedding(len(topic_to_idx), len(subtopic_to_idx)).to(device)


def flatten_val_impression_samples(window_info):
    samples = []
    for rec in window_info.get('window_records', []):
        cands = rec.get('candidate_news') or []
        labels = rec.get('labels') or []
        if not cands or sum(labels) == 0:
            continue
        samples.append((rec, cands, labels))
    return samples


def build_record_batch_window_info(parent_window, records, cand_lists, label_lists):
    keys = list(range(len(records)))
    user_event_time = {}
    if USE_SESSION_EVENT_TIME:
        for i, rec in enumerate(records):
            user_event_time[i] = rec['event_time']
    batch_window = {
        'start_time': parent_window['start_time'],
        'end_time': parent_window['end_time'],
        'user_event_time': user_event_time,
        'user_click_news': {},
        'user_click_news_topics': {},
        'user_click_news_subtopics': {},
        'user_candidate_news': {},
        'user_candidate_news_topics': {},
        'user_candidate_news_subtopics': {},
        'target': {},
    }
    for i, (rec, cands, labels) in enumerate(zip(records, cand_lists, label_lists)):
        batch_window['user_click_news'][i] = rec['click_news']
        batch_window['user_click_news_topics'][i] = rec['click_topics']
        batch_window['user_click_news_subtopics'][i] = rec['click_subtopics']
        batch_window['user_candidate_news'][i] = cands
        batch_window['user_candidate_news_topics'][i] = [news_vert.get(nid, 0) for nid in cands]
        batch_window['user_candidate_news_subtopics'][i] = [news_subvert.get(nid, 0) for nid in cands]
        batch_window['target'][i] = labels
    return batch_window, keys


def build_batch_tensors(active_users, user_click_news, user_candidate_news, target, global_news_dict):
    batch_size = len(active_users)
    max_click_len = max(len(user_click_news[user]) for user in active_users)
    max_candidate_len = max(len(user_candidate_news[user]) for user in active_users)
    batch_clicks = torch.zeros((batch_size, max_click_len, MAX_TITLE), dtype=torch.long)
    batch_candidates = torch.zeros((batch_size, max_candidate_len, MAX_TITLE), dtype=torch.long)
    batch_targets = []
    for i, user in enumerate(active_users):
        for j, news_id in enumerate(user_click_news[user]):
            if news_id in global_news_dict:
                title_tokens = global_news_dict[news_id]
                batch_clicks[i, j, :len(title_tokens)] = torch.tensor(title_tokens)
        for j, news_id in enumerate(user_candidate_news[user]):
            if news_id in global_news_dict:
                title_tokens = global_news_dict[news_id]
                batch_candidates[i, j, :len(title_tokens)] = torch.tensor(title_tokens)
        batch_targets.append(torch.tensor(target[user], dtype=torch.float32))
    return batch_clicks, batch_candidates, batch_targets, max_click_len, max_candidate_len


def predict(news_index,news_publish_time_array,global_news_dict,topic_to_idx,subtopic_to_idx,model,topic_embedding,val_time_windows,criterion):
    model.eval()
    topic_embedding.eval()
    all_batch_aucs = []
    all_batch_mrr=[]
    all_batch_ndcg5=[]
    all_batch_ndcg10=[]
    with torch.no_grad():
        val_loop = tqdm(enumerate(val_time_windows), total=len(val_time_windows))
        for window_idx, window_info in val_loop:
            if (len(window_info['active_users']) == 0):
                continue
            use_val_records = VAL_USE_WINDOW_RECORDS and window_info.get('window_records')
            batch_size = 4 if use_val_records else 8
            if use_val_records:
                val_samples = flatten_val_impression_samples(window_info)
                print(f'测试窗 impression 数: {len(val_samples)}')
                ranges = range(0, len(val_samples), batch_size)
            else:
                win_active_users = list(window_info['active_users'])
                user_click_news = window_info['user_click_news']
                user_candidate_news = window_info['user_candidate_news']
                target = window_info['target']
                ranges = range(0, len(win_active_users), batch_size)

            for i in ranges:
                if use_val_records:
                    chunk = val_samples[i:i + batch_size]
                    if not chunk:
                        continue
                    records = [rec for rec, _, _ in chunk]
                    cand_lists = [cands for _, cands, _ in chunk]
                    label_lists = [labels for _, _, labels in chunk]
                    batch_window, active_users = build_record_batch_window_info(
                        window_info, records, cand_lists, label_lists)
                    batch_clicks, batch_candidates, batch_targets, max_click_len, max_candidate_len = build_batch_tensors(
                        active_users, batch_window['user_click_news'], batch_window['user_candidate_news'],
                        batch_window['target'], global_news_dict)
                    score_window = batch_window
                    true_lens = [len(labs) for labs in label_lists]
                else:
                    active_users = win_active_users[i:i + batch_size]
                    batch_clicks, batch_candidates, batch_targets, max_click_len, max_candidate_len = build_batch_tensors(
                        active_users, user_click_news, user_candidate_news, target, global_news_dict)
                    score_window = window_info
                    true_lens = [len(target[u]) for u in active_users]

                if batch_candidates.numel() == 0:
                    continue
                batch_clicks = batch_clicks.to(device)
                batch_candidates = batch_candidates.to(device)
                padded_targets = [F.pad(t, (0, max_candidate_len - t.size(0))) for t in batch_targets]
                batch_targets_t = torch.stack(padded_targets).to(device)

                co_clicked_per_cand, co_candidate_vecs = news_encoder(batch_clicks, batch_candidates)
                outputs, _ = score_candidates(
                    model, topic_embedding, co_clicked_per_cand, co_candidate_vecs,
                    score_window, active_users, news_index, news_publish_time_array,
                    topic_to_idx, subtopic_to_idx, max_click_len, max_candidate_len, device,
                    joint_scoring=JOINT_CANDIDATE_SCORING,
                    news_pop_buckets=news_pop_buckets if USE_POPULARITY_GATE else None)
                batch_scores = outputs.detach().cpu().numpy()
                batch_labels = batch_targets_t.detach().cpu().numpy()
                for idx, n_cand in enumerate(true_lens):
                    if n_cand == 0:
                        continue
                    scores = batch_scores[idx, :n_cand]
                    labels = batch_labels[idx, :n_cand]
                    if np.isnan(scores).any():
                        continue
                    metrics = evaluate_impression(scores, labels)
                    if metrics is None:
                        continue
                    auc, mrr, ndcg5, ndcg10 = metrics
                    all_batch_aucs.append(auc)
                    all_batch_mrr.append(mrr)
                    all_batch_ndcg5.append(ndcg5)
                    all_batch_ndcg10.append(ndcg10)
        val_auc = np.mean(all_batch_aucs) if all_batch_aucs else 0.0
        val_mrr = np.mean(all_batch_mrr) if all_batch_mrr else 0.0
        val_ndcg5 = np.mean(all_batch_ndcg5) if all_batch_ndcg5 else 0.0
        val_ndcg10 = np.mean(all_batch_ndcg10) if all_batch_ndcg10 else 0.0
    return val_auc, val_mrr, val_ndcg5, val_ndcg10
# 载入模型
model_path = 'best.pt'
if not os.path.exists(model_path):
    model_path = 'best_model-new(1,2,2).pth'
checkpoint = torch.load(model_path, map_location=device, weights_only=False)

if isinstance(checkpoint, dict) and 'model' in checkpoint:
    state_dict = checkpoint['model']
    if 'topic_embedding' in checkpoint:
        topic_embedding.load_state_dict(checkpoint['topic_embedding'])
else:
    state_dict = checkpoint

model_dict = model.state_dict()
pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict}
unloaded_keys = set(model_dict.keys()) - set(pretrained_dict.keys())
if unloaded_keys:
    print(f"警告：以下参数未加载: {unloaded_keys}")
    for key in unloaded_keys:
        if 'weight' in key:
            nn.init.xavier_uniform_(model_dict[key])
        elif 'bias' in key:
            nn.init.zeros_(model_dict[key])

model_dict.update(pretrained_dict)
model.load_state_dict(model_dict)

print(f"start test")
val_auc, val_mrr, val_ndcg5, val_ndcg10= predict(news_index,news_publish_time_array,global_news_dict,topic_to_idx,subtopic_to_idx,model,topic_embedding,val_time_windows,criterion)

# # 输出g参数分布（不修改任何其他函数，仅在当前代码块计算g）
# with torch.no_grad():
#     model.eval()
#     news_encoder.eval()
#
#     # 1. 选取第一个有活跃用户的有效测试窗口
#     test_window = None
#     for window in val_time_windows:
#         if len(window['active_users']) > 0:
#             test_window = window
#             break
#     if test_window is None:
#         raise ValueError("验证集中无有效时间窗口数据！")
#
#     # 2. 选取该窗口的第一个活跃用户（构造测试样本）
#     active_users = list(test_window['active_users'])
#     test_user = active_users[0] if active_users else None
#     if test_user is None:
#         raise ValueError("当前窗口无活跃用户！")
#
#     # 3. 提取该用户的点击/候选新闻ID并构造输入张量（和predict逻辑一致）
#     test_click_news_ids = test_window['user_click_news'][test_user]
#     test_candidate_news_ids = test_window['user_candidate_news'][test_user]
#
#     # 3.1 构造test_clicks/test_candidates张量（模型输入格式）
#     max_click_len = len(test_click_news_ids)
#     test_clicks = torch.zeros((1, max_click_len, MAX_TITLE), dtype=torch.long).to(
#         device)  # [1, max_click_len, MAX_TITLE]
#     for j, news_id in enumerate(test_click_news_ids):
#         if news_id in global_news_dict:
#             title_tokens = global_news_dict[news_id]
#             test_clicks[0, j, :len(title_tokens)] = torch.tensor(title_tokens).to(device)
#
#     max_candidate_len = len(test_candidate_news_ids)
#     test_candidates = torch.zeros((1, max_candidate_len, MAX_TITLE), dtype=torch.long).to(
#         device)  # [1, max_cand_len, MAX_TITLE]
#     for j, news_id in enumerate(test_candidate_news_ids):
#         if news_id in global_news_dict:
#             title_tokens = global_news_dict[news_id]
#             test_candidates[0, j, :len(title_tokens)] = torch.tensor(title_tokens).to(device)
#
#
#     # -------------------------- 核心：复现DocEncoder中g的计算逻辑 --------------------------
#     # 4. 复用news_encoder的层，计算原始特征（clicked_news_vec/candidate_news_vec）
#     def get_raw_features(news_encoder, input_tensor):
#         """复现DocEncoder中原始特征的计算逻辑（无co-attention融合）"""
#         input_tensor = input_tensor.long()
#         if input_tensor.numel() == 0:
#             return torch.zeros((input_tensor.size(0), MAX_TITLE + 2, 400), device=input_tensor.device)
#
#         title_input = input_tensor[:, :, :MAX_TITLE]
#         B, N, L = title_input.size()
#         title_input_flat = title_input.view(-1, L)
#
#         # 嵌入层
#         title_vecs_flat = news_encoder.title_embedding(title_input_flat)  # [B*N, L, 300]
#         dropped_vecs = news_encoder.dropout(title_vecs_flat)
#
#         # 多尺度CNN
#         cnn_input = dropped_vecs.transpose(1, 2)  # [B*N, 300, L]
#         conv_outputs = []
#         for conv in news_encoder.cnn_layers:
#             conv_out = torch.relu(conv(cnn_input))
#             conv_outputs.append(conv_out)
#         cnn_features = torch.cat(conv_outputs, dim=1).transpose(1, 2)  # [B*N, L, 400]
#
#         # 自注意力
#         self_attn = news_encoder.self_attention(cnn_features, cnn_features, cnn_features)
#
#         # 注意力池化
#         attn_weights = torch.softmax(news_encoder.attention(self_attn), dim=1)
#         news_vec_flat = torch.sum(self_attn * attn_weights, dim=1)  # [B*N, 400]
#
#         # 恢复形状
#         news_vec = news_vec_flat.view(B, N, -1)  # [B, N, 400]
#         return news_vec
#
#
#     # 计算原始特征（融合前的clicked/candidate向量）
#     clicked_news_vec_raw = get_raw_features(news_encoder, test_clicks)
#     candidate_news_vec_raw = get_raw_features(news_encoder, test_candidates)
#
#     # 5. 计算co-attention交互特征
#     clicked_to_candidate = news_encoder.co_attention(clicked_news_vec_raw, candidate_news_vec_raw,
#                                                      candidate_news_vec_raw)
#     candidate_to_clicked = news_encoder.co_attention(candidate_news_vec_raw, clicked_news_vec_raw, clicked_news_vec_raw)
#
#     # 6. 计算门控向量g（核心：调用fusion_gate）
#     gate_clicked_final = news_encoder.fusion_gate(torch.cat([clicked_news_vec_raw, clicked_to_candidate], dim=-1))
#     gate_candidate_final = news_encoder.fusion_gate(torch.cat([candidate_news_vec_raw, candidate_to_clicked], dim=-1))
#
#     # 7. 转换为numpy用于统计/可视化
#     gate_clicked_final_np = gate_clicked_final.cpu().numpy()
#     gate_candidate_final_np = gate_candidate_final.cpu().numpy()
#
# # 可视化g的最终分布
# import matplotlib.pyplot as plt
#
# plt.figure(figsize=(12, 5))
# # 点击新闻的g分布
# plt.subplot(1, 2, 1)
# plt.hist(gate_clicked_final_np.flatten(), bins=50, alpha=0.7, color='blue')
# plt.title('Final Gate G (Clicked News) Distribution')
# plt.xlabel('G Value')
# plt.ylabel('Count')
# # 候选新闻的g分布
# plt.subplot(1, 2, 2)
# plt.hist(gate_candidate_final_np.flatten(), bins=50, alpha=0.7, color='orange')
# plt.title('Final Gate G (Candidate News) Distribution')
# plt.xlabel('G Value')
# plt.ylabel('Count')
# plt.savefig('final_g_distribution.png')
# plt.close()
#
# # 输出最终统计结果（鲁棒性处理）
# print("=" * 50)
# print("Final Gate G Statistics (After Training):")
# # 点击新闻g统计
# if gate_clicked_final_np.size > 0:
#     g_click_mean = gate_clicked_final_np.mean()
#     g_click_std = gate_clicked_final_np.std()
#     g_click_high = (gate_clicked_final_np > 0.8).sum() / gate_clicked_final_np.size
# else:
#     g_click_mean = g_click_std = g_click_high = 0.0
#
# # 候选新闻g统计
# if gate_candidate_final_np.size > 0:
#     g_cand_mean = gate_candidate_final_np.mean()
#     g_cand_std = gate_candidate_final_np.std()
#     g_cand_high = (gate_candidate_final_np > 0.8).sum() / gate_candidate_final_np.size
# else:
#     g_cand_mean = g_cand_std = g_cand_high = 0.0
#
# print(f"Clicked News G: mean={g_click_mean:.3f}, std={g_click_std:.3f}, high(>0.8)={g_click_high:.3f}")
# print(f"Candidate News G: mean={g_cand_mean:.3f}, std={g_cand_std:.3f}, high(>0.8)={g_cand_high:.3f}")
# print("=" * 50)

# 创建一个字典来保存结果
results = {
    'Metric': ['AUC', 'MRR', 'nDCG@5', 'nDCG@10'],
    'Score': [val_auc, val_mrr, val_ndcg5, val_ndcg10]
}

print(results)