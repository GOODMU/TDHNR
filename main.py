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
from sklearn.metrics import roc_auc_score
import new_data_gegeration_test as ts
import new_data_generation_train as tr
from torch.optim.lr_scheduler import MultiStepLR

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

# 时间窗参数
train_time_window_size = 3600 * 24  # 时间窗大小为 1 天
train_slide_step = 3600 * 12  # 滑动步长为 12 小时
test_time_window_size = 3600 * 23 # 时间窗大小为 1/4 天
test_slide_step = 3600 * 24  # 滑动步长为3小时

# 生成时间窗口数据(train)
config_train = {
    'day': 3600 * 24 * 2,
    'data_root_path': data_root_path_train,
    'popularity_path': data_root_path_popularity,
    'behaviors_file': 'behaviors.tsv',
}
dg_train = tr.DataGeneration(config_train, news_index)
train_news_publish_time_array = dg_train.news_publish_time
uc_train = tr.UserContent(dg_train, news_vert, news_subvert)
if os.path.exists('all_time_windows_caum.pkl'):
    all_time_windows = uc_train.load_saved_time_windows('all_time_windows_caum.pkl')
else:
    all_time_windows = uc_train.load_user_data_by_time_window(train_time_window_size, train_slide_step)
    uc_train.save_time_windows(all_time_windows, 'all_time_windows_caum.pkl')
# 生成test时间窗口数据
config_test = {
      'day':3600 * 24,
      'data_root_path':data_root_path_test,
      'popularity_path': data_root_path_popularity,
      'behaviors_file': 'behaviors.tsv',
}
dg_test = ts.DataGeneration(config_test, news_index)
val_news_publish_time_array = dg_test.news_publish_time
uc_test = ts.UserContent(dg_test, news_vert, news_subvert)
if os.path.exists('val_time_windows_caum.pkl'):
    val_time_windows = uc_test.load_saved_time_windows('val_time_windows_caum.pkl')
else:
    val_time_windows = uc_test.load_user_data_by_time_window(test_time_window_size, test_slide_step)
    uc_test.save_time_windows(val_time_windows, 'val_time_windows_caum.pkl')
train_lr = TRAIN_LR if TRAIN_LOSS == 'caum_softmax' else 5e-4
print('时间窗数据加载完成')
print(f'训练范式: 滑动时间窗(路线C), 损失={TRAIN_LOSS}, lr={train_lr}, npratio={npratio}')
print(f'跨窗兴趣注入={USE_CROSS_WINDOW_REPR}(blend={PRIOR_REPR_BLEND}), '
      f'session时间衰减={USE_SESSION_EVENT_TIME}')
print(f'训练打分: joint={TRAIN_JOINT_SCORING}, 验证/测试打分: joint={JOINT_CANDIDATE_SCORING}, '
      f'val_impression={VAL_USE_WINDOW_RECORDS}')
print(f'流行度门控={USE_POPULARITY_GATE}(n_pop={N_POP_BUCKETS}), CTR图边权α={CTR_GRAPH_ALPHA}, '
      f'val_CE={VAL_USE_CAUM_SOFTMAX}')
if all_time_windows:
    w0 = all_time_windows[0]
    n_rec = len(w0.get('window_records', []))
    sample_ncand = None
    for rec in w0.get('window_records', [])[:5]:
        groups = rec.get('train_groups') or []
        if groups:
            sample_ncand = len(groups[0][0])
            break
    print(f'训练窗数={len(all_time_windows)}, 首窗 behavior 记录数={n_rec}, '
          f'user_train_groups={bool(w0.get("user_train_groups"))}, '
          f'样本候选数(应=1+npratio)={sample_ncand}')
model,news_encoder,inter_model, = create_model(title_word_embedding_matrix,2)
model.to(device)

# 流行度分桶 + 全局 CTR（对齐 PPSR/TCCM）
_beh_paths = [
    os.path.join(data_root_path_train, 'behaviors.tsv'),
    os.path.join(data_root_path_test, 'behaviors.tsv'),
]
news_pop_buckets = build_news_pop_buckets(_beh_paths, n_pop=N_POP_BUCKETS) if USE_POPULARITY_GATE else {}
_news_ctr_map = build_news_ctr_map(_beh_paths)
set_global_news_ctr(_news_ctr_map)
print(f'流行度分桶新闻数={len(news_pop_buckets)}, 全局CTR新闻数={len(_news_ctr_map)}')

# 构造全局映射dict
global_topics = set(news_vert.values())
global_subtopics = set(news_subvert.values())
topic_to_idx = {t: idx for idx, t in enumerate(global_topics)}
subtopic_to_idx = {s: idx for idx, s in enumerate(global_subtopics)}
topic_embedding = TopicEmbedding(len(topic_to_idx), len(subtopic_to_idx)).to(device)


class ConfidencePenaltyBCEWithLogitsLoss(nn.Module):
    def __init__(self, penalty_weight=0.1, penalty_power=2, pos_weight=None, reduction='mean'):
        """
        带置信度惩罚和正负样本权重的二元交叉熵损失

        参数:
            penalty_weight: 惩罚项权重，控制惩罚强度
            penalty_power: 惩罚项指数，控制惩罚曲线的陡峭程度
            pos_weight: 正样本权重，若为None则不使用权重
            reduction: 'mean'、'sum' 或 'none'，与 BCEWithLogitsLoss 一致
        """
        super().__init__()
        self.bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='none')
        self.penalty_weight = penalty_weight
        self.penalty_power = penalty_power
        self.reduction = reduction
        self.pos_weight = pos_weight  # 保存用于惩罚项的权重

    def forward(self, logits, targets):
        # 1. 计算标准 BCE 损失（已应用 pos_weight）
        bce = self.bce_loss(logits, targets)

        # 2. 计算置信度惩罚项
        probs = torch.sigmoid(logits)
        distance = torch.abs(probs - 0.5)
        penalty = torch.pow(0.5 - distance, self.penalty_power)

        # 3. 若设置了 pos_weight，将惩罚项也应用权重（可选）
        if self.pos_weight is not None:
            penalty = penalty * (targets * self.pos_weight + (1 - targets))

        # 4. 合并损失
        loss = bce + self.penalty_weight * penalty

        # 5. 按指定方式 reduction
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss
# BPR损失函数，与论文公式一致
def bpr_loss(outputs, batch_targets):
    """
    outputs: [B, N_cand] 各候选的预测得分
    batch_targets: [B, N_cand] 0/1 标签
    BPR loss: -1/H * Σ log(σ(ŷ_pos - ŷ_neg))
    """
    losses = []
    for i in range(batch_targets.size(0)):
        pos_mask = batch_targets[i] == 1
        neg_mask = batch_targets[i] == 0
        if pos_mask.sum() == 0 or neg_mask.sum() == 0:
            continue
        pos_indices = torch.where(pos_mask)[0]
        neg_indices = torch.where(neg_mask)[0]
        for pos_idx in pos_indices:
            neg_idx = neg_indices[torch.randint(0, len(neg_indices), (1,))]
            diff = outputs[i, pos_idx] - outputs[i, neg_idx]
            losses.append(-torch.log(torch.sigmoid(diff) + 1e-10))
    if len(losses) == 0:
        return torch.tensor(0.0, device=outputs.device, requires_grad=True)
    return torch.stack(losses).mean()


def caum_softmax_loss(outputs, batch_targets):
    """在 1+npratio 候选上做 softmax CE；正例位置由 labels 的 argmax 决定（支持 shuffle）。"""
    if outputs.size(0) == 0:
        return torch.tensor(0.0, device=outputs.device, requires_grad=True)
    target = batch_targets.argmax(dim=1).long()
    return F.cross_entropy(outputs, target)


if TRAIN_LOSS == 'caum_softmax':
    criterion_tr = caum_softmax_loss
else:
    criterion_tr = bpr_loss
criterion_ts = caum_softmax_loss if VAL_USE_CAUM_SOFTMAX else bpr_loss
# 假设正样本稀少，设置权重为 5
# criterion_tr = ConfidencePenaltyBCEWithLogitsLoss(
#     penalty_weight=0.5,
#     penalty_power=2,
#     pos_weight=torch.tensor(1.0)  # 正样本损失权重
# )
# class LogisticRankingLoss(nn.Module):
#     def __init__(self):
#         super().__init__()
#
#     def forward(self, logits, targets):
#         # 分离正样本和负样本的logits
#         pos_mask = targets == 1
#         neg_mask = targets == 0
#
#         logits_pos = logits[pos_mask]
#         logits_neg = logits[neg_mask]
#
#         # 计算所有正负样本对的logistic损失
#         pos_expanded = logits_pos.unsqueeze(1)  # [N_pos, 1]
#         neg_expanded = logits_neg.unsqueeze(0)  # [1, N_neg]
#
#         # 计算log(1 + e^(负样本logits - 正样本logits))
#         diff = neg_expanded - pos_expanded  # [N_pos, N_neg]
#         loss = torch.log(1 + torch.exp(diff))
#
#         # 对所有样本对取平均
#         return loss.mean()
# criterion_ts = LogisticRankingLoss()
# criterion_tr = LogisticRankingLoss()
# optimizer = optim.Adam(list(model.parameters()) + list(topic_embedding.parameters()), lr=0.0001)
optimizer = optim.Adam(
    list(model.parameters()) + list(topic_embedding.parameters()),
    lr=train_lr,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=1e-5,  # 对齐 PPSR
)

# 对齐 PPSR：MultiStepLR
scheduler = MultiStepLR(optimizer, milestones=LR_MILESTONES, gamma=LR_GAMMA)

def get_news(news,doc_id):
    return news[doc_id]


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


def flatten_window_record_samples(window_info):
    """滑动时间窗内每条 behavior 独立展开（路线 C，保留窗内全部 session）。"""
    samples = []
    for rec in window_info.get('window_records', []):
        for cands, labels in rec.get('train_groups', []):
            cands, labels = shuffle_train_group(cands, labels)
            samples.append((rec, cands, labels))
    return samples


def flatten_val_impression_samples(window_info):
    """验证/测试：按 window_records 逐 impression，避免 uid 覆盖。"""
    samples = []
    for rec in window_info.get('window_records', []):
        cands = rec.get('candidate_news') or []
        labels = rec.get('labels') or []
        if not cands or sum(labels) == 0:
            continue
        samples.append((rec, cands, labels))
    return samples


def flatten_caum_train_samples(win_active_users, user_train_groups):
    samples = []
    for uid in win_active_users:
        for cands, labels in user_train_groups.get(uid, []):
            cands, labels = shuffle_train_group(cands, labels)
            samples.append((uid, cands, labels))
    return samples


def build_record_batch_window_info(parent_window, records, cand_lists, label_lists):
    """为 batch 构造临时 window_info；batch key 为 0..B-1，使用每条 behavior 自己的 history。"""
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


def train_forward_batch(active_users, batch_clicks, batch_candidates, batch_targets,
                        max_click_len, max_candidate_len, window_info, window_idx,
                        accumulated_user_reprs, real_uids=None, joint_scoring=None):
    batch_clicks = batch_clicks.to(device)
    batch_candidates = batch_candidates.to(device)
    padded_targets = [F.pad(t, (0, max_candidate_len - t.size(0))) for t in batch_targets]
    batch_targets_t = torch.stack(padded_targets).to(device)

    co_clicked_per_cand, co_candidate_vecs = news_encoder(batch_clicks, batch_candidates)
    if joint_scoring is None:
        joint_scoring = TRAIN_JOINT_SCORING
    prior_user_reprs, prior_mask = build_prior_user_repr_batch(
        real_uids, accumulated_user_reprs, device)
    outputs, user_reprs = score_candidates(
        model, topic_embedding, co_clicked_per_cand, co_candidate_vecs,
        window_info, active_users, news_index, train_news_publish_time_array,
        topic_to_idx, subtopic_to_idx, max_click_len, max_candidate_len, device,
        joint_scoring=joint_scoring, prior_user_reprs=prior_user_reprs, prior_mask=prior_mask,
        news_pop_buckets=news_pop_buckets if USE_POPULARITY_GATE else None)

    uid_list = real_uids if real_uids is not None else active_users
    return outputs, batch_targets_t, user_reprs, uid_list


def update_accumulated_user_reprs(accumulated_user_reprs, uid_list, user_reprs):
    """backward/step 之后更新跨窗用户表示，避免计算图二次回传。"""
    with torch.no_grad():
        for idx, uid in enumerate(uid_list):
            ut = user_reprs[idx].detach().cpu()
            if uid in accumulated_user_reprs:
                u = accumulated_user_reprs[uid]
                w_sim = torch.clamp(F.cosine_similarity(ut, u, dim=0), min=0.0)
                accumulated_user_reprs[uid] = (w_sim * ut + (1 - w_sim) * u).clone()
            else:
                accumulated_user_reprs[uid] = ut.clone()


def save_training_checkpoint(path, epoch, model, topic_embedding, optimizer, scheduler,
                             best_val_auc, best_epoch, early_stopping_counter,
                             train_losses, val_losses, lr_history, val_auc=None):
    checkpoint = {
        'epoch': epoch,
        'model': model.state_dict(),
        'topic_embedding': topic_embedding.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'best_val_auc': best_val_auc,
        'best_epoch': best_epoch,
        'early_stopping_counter': early_stopping_counter,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'lr_history': lr_history,
    }
    if val_auc is not None:
        checkpoint['val_auc'] = val_auc
    torch.save(checkpoint, path)


def save_best_checkpoint(path, epoch, model, topic_embedding, val_auc):
    torch.save({
        'epoch': epoch,
        'val_auc': val_auc,
        'model': model.state_dict(),
        'topic_embedding': topic_embedding.state_dict(),
    }, path)


def load_training_checkpoint(path, model, topic_embedding, optimizer, scheduler, device):
    """从 last.pt 恢复训练状态，返回下一 epoch 索引及训练历史。"""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    topic_embedding.load_state_dict(checkpoint['topic_embedding'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    scheduler.load_state_dict(checkpoint['scheduler'])
    # 将 optimizer 内部 tensor 移到当前 device
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)

    last_epoch = int(checkpoint['epoch'])
    resume_state = {
        'start_epoch': last_epoch + 1,
        'best_val_auc': checkpoint.get('best_val_auc', 0.0),
        'best_epoch': checkpoint.get('best_epoch', 0),
        'early_stopping_counter': checkpoint.get('early_stopping_counter', 0),
        'train_losses': checkpoint.get('train_losses', []),
        'val_losses': checkpoint.get('val_losses', []),
        'lr_history': checkpoint.get('lr_history', []),
        'last_val_auc': checkpoint.get('val_auc'),
    }
    print(f'已加载 checkpoint: {path}')
    print(f'  完成 epoch: {last_epoch + 1}, 下一 epoch: {resume_state["start_epoch"] + 1}')
    print(f'  best_val_auc: {resume_state["best_val_auc"]:.4f} (epoch {resume_state["best_epoch"] + 1})')
    if resume_state['last_val_auc'] is not None:
        print(f'  上次 val_auc: {resume_state["last_val_auc"]:.4f}')
    return resume_state


def train_model(news_index, train_news_publish_time_array, val_news_publish_time_array, global_news_dict, topic_to_idx, subtopic_to_idx, model, topic_embedding, all_time_windows, val_time_windows, criterion_tr, criterion_ts, optimizer, scheduler, epochs, resume_state=None):
    train_losses = []
    val_losses = []
    ## 训练阶段
    # 早停参数设置
    patience = 8  # 耐心值，即验证集性能在多少个连续的 epoch 中没有提升时停止训练
    if resume_state:
        start_epoch = resume_state['start_epoch']
        best_val_auc = resume_state['best_val_auc']
        best_epoch = resume_state['best_epoch']
        early_stopping_counter = resume_state['early_stopping_counter']
        train_losses = resume_state['train_losses']
        val_losses = resume_state['val_losses']
        lr_history = resume_state['lr_history']
    else:
        start_epoch = 0
        best_val_auc = 0
        best_epoch = 0
        early_stopping_counter = 0
        train_losses = []
        val_losses = []
        lr_history = []

    if start_epoch >= epochs:
        print(f'checkpoint 已完成 {start_epoch} 个 epoch，达到上限 {epochs}，跳过训练')
        return train_losses, val_losses, best_epoch, lr_history

    for epoch in range(start_epoch, epochs):
        # before = torch.norm(next(model.parameters()))
        model.train()
        topic_embedding.train() # 设置模型为训练模式
        loop = tqdm(enumerate(all_time_windows), total=len(all_time_windows), desc=f"epoch={epoch}")
        total_loss = 0
        total_samples = 0
        accumulated_user_reprs = {}  # {user_id: repr_tensor}
        for window_idx, window_info in loop:
            if(len(window_info['active_users'])==0):
                continue
            win_active_users = list(window_info['active_users'])
            user_click_news = window_info['user_click_news']
            user_candidate_news = window_info['user_candidate_news']
            target = window_info['target']
            user_click_news_topics = window_info['user_click_news_topics']
            user_click_news_subtopics = window_info['user_click_news_subtopics']
            user_candidate_news_topics = window_info['user_candidate_news_topics']
            user_candidate_news_subtopics = window_info['user_candidate_news_subtopics']
            user_train_groups = window_info.get('user_train_groups')
            use_window_records = SLIDING_WINDOW_TRAIN and window_info.get('window_records')
            use_caum_groups = TRAIN_LOSS == 'caum_softmax' and (use_window_records or user_train_groups)

            batch_size = 32
            if use_caum_groups and use_window_records:
                window_samples = flatten_window_record_samples(window_info)
                for i in range(0, len(window_samples), batch_size):
                    chunk = window_samples[i:i + batch_size]
                    if not chunk:
                        continue
                    records = [rec for rec, _, _ in chunk]
                    cand_lists = [cands for _, cands, _ in chunk]
                    label_lists = [labels for _, _, labels in chunk]
                    real_uids = [rec['uid'] for rec in records]
                    batch_window, active_users = build_record_batch_window_info(
                        window_info, records, cand_lists, label_lists)
                    batch_clicks, batch_candidates, batch_targets, max_click_len, max_candidate_len = build_batch_tensors(
                        active_users, batch_window['user_click_news'], batch_window['user_candidate_news'],
                        batch_window['target'], global_news_dict)
                    outputs, batch_targets_t, user_reprs, uid_list = train_forward_batch(
                        active_users, batch_clicks, batch_candidates, batch_targets,
                        max_click_len, max_candidate_len, batch_window, window_idx,
                        accumulated_user_reprs, real_uids=real_uids)
                    n_cand = outputs.size(1)
                    if n_cand > 0:
                        outputs = outputs[:, :n_cand]
                        batch_targets_t = batch_targets_t[:, :n_cand]
                    loss = criterion_tr(outputs, batch_targets_t)
                    optimizer.zero_grad()
                    loss.backward()
                    if GRAD_CLIP_NORM and GRAD_CLIP_NORM > 0:
                        torch.nn.utils.clip_grad_norm_(
                            list(model.parameters()) + list(topic_embedding.parameters()),
                            GRAD_CLIP_NORM)
                    optimizer.step()
                    update_accumulated_user_reprs(accumulated_user_reprs, uid_list, user_reprs)
                    total_loss += loss.item() * len(batch_targets_t)
                    total_samples += len(batch_targets_t)
            elif use_caum_groups:
                window_samples = flatten_caum_train_samples(win_active_users, user_train_groups)
                for i in range(0, len(window_samples), batch_size):
                    chunk = window_samples[i:i + batch_size]
                    if not chunk:
                        continue
                    active_users = [uid for uid, _, _ in chunk]
                    user_cands = {uid: cands for uid, cands, _ in chunk}
                    user_labels = {uid: labels for uid, _, labels in chunk}
                    batch_clicks, batch_candidates, batch_targets, max_click_len, max_candidate_len = build_batch_tensors(
                        active_users, user_click_news, user_cands, user_labels, global_news_dict)
                    outputs, batch_targets_t, user_reprs, uid_list = train_forward_batch(
                        active_users, batch_clicks, batch_candidates, batch_targets,
                        max_click_len, max_candidate_len, window_info, window_idx, accumulated_user_reprs)
                    n_cand = outputs.size(1)
                    if n_cand > 0:
                        outputs = outputs[:, :n_cand]
                        batch_targets_t = batch_targets_t[:, :n_cand]
                    loss = criterion_tr(outputs, batch_targets_t)
                    optimizer.zero_grad()
                    loss.backward()
                    if GRAD_CLIP_NORM and GRAD_CLIP_NORM > 0:
                        torch.nn.utils.clip_grad_norm_(
                            list(model.parameters()) + list(topic_embedding.parameters()),
                            GRAD_CLIP_NORM)
                    optimizer.step()
                    update_accumulated_user_reprs(accumulated_user_reprs, uid_list, user_reprs)
                    total_loss += loss.item() * len(batch_targets_t)
                    total_samples += len(batch_targets_t)
            else:
                if TRAIN_LOSS == 'caum_softmax':
                    loop.write('警告: 训练 pkl 缺少 user_train_groups，回退 BPR；请重新生成 all_time_windows_caum.pkl')
                for i in range(0, len(win_active_users), batch_size):
                    active_users = win_active_users[i:i + batch_size]
                    if len(active_users) == 0:
                        continue
                    batch_clicks, batch_candidates, batch_targets, max_click_len, max_candidate_len = build_batch_tensors(
                        active_users, user_click_news, user_candidate_news, target, global_news_dict)
                    outputs, batch_targets_t, user_reprs, uid_list = train_forward_batch(
                        active_users, batch_clicks, batch_candidates, batch_targets,
                        max_click_len, max_candidate_len, window_info, window_idx,
                        accumulated_user_reprs, real_uids=active_users)
                    loss = criterion_tr(outputs, batch_targets_t)
                    optimizer.zero_grad()
                    loss.backward()
                    if GRAD_CLIP_NORM and GRAD_CLIP_NORM > 0:
                        torch.nn.utils.clip_grad_norm_(
                            list(model.parameters()) + list(topic_embedding.parameters()),
                            GRAD_CLIP_NORM)
                    optimizer.step()
                    update_accumulated_user_reprs(accumulated_user_reprs, uid_list, user_reprs)
                    total_loss += loss.item() * len(batch_targets_t)
                    total_samples += len(batch_targets_t)
            loop.set_postfix(train_loss=total_loss / max(total_samples, 1))
        epoch_loss = total_loss / total_samples
        train_losses.append(epoch_loss)
        # after = torch.norm(next(model.parameters()))
        # print(f"参数范数变化: {before} → {after}")
        print(f'Epoch {epoch + 1}, Total Loss: {epoch_loss}')
        ## 验证阶段
        all_batch_aucs = []
        all_batch_mrr = []
        all_batch_ndcg5 = []
        all_batch_ndcg10 = []
        model.eval()
        topic_embedding.eval()  # 设置模型为评估模式
        val_loss = 0
        total_samples = 0
        with torch.no_grad():
            val_loop = tqdm(enumerate(val_time_windows), total=len(val_time_windows), desc=f"Validation Epoch={epoch}")
            for window_idx, window_info in val_loop:
                if (len(window_info['active_users']) == 0):
                    continue
                use_val_records = VAL_USE_WINDOW_RECORDS and window_info.get('window_records')
                # 逐候选打分较慢：impression 级评估用较小 batch
                batch_size = 4 if use_val_records else 8
                if use_val_records:
                    val_samples = flatten_val_impression_samples(window_info)
                    sample_iter = range(0, len(val_samples), batch_size)
                else:
                    win_active_users = list(window_info['active_users'])
                    user_click_news = window_info['user_click_news']
                    user_candidate_news = window_info['user_candidate_news']
                    target = window_info['target']
                    sample_iter = range(0, len(win_active_users), batch_size)

                for i in sample_iter:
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
                        score_window, active_users, news_index, val_news_publish_time_array,
                        topic_to_idx, subtopic_to_idx, max_click_len, max_candidate_len, device,
                        joint_scoring=JOINT_CANDIDATE_SCORING,
                        news_pop_buckets=news_pop_buckets if USE_POPULARITY_GATE else None)
                    loss = criterion_ts(outputs, batch_targets_t)
                    val_loss += loss.item() * len(batch_targets_t)
                    total_samples += len(batch_targets_t)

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
                        all_batch_aucs.append(metrics[0])
                        all_batch_mrr.append(metrics[1])
                        all_batch_ndcg5.append(metrics[2])
                        all_batch_ndcg10.append(metrics[3])
                val_loop.set_postfix(val_loss=val_loss / max(total_samples, 1))
            val_auc = np.mean(all_batch_aucs) if all_batch_aucs else 0.0
            val_mrr = np.mean(all_batch_mrr) if all_batch_mrr else 0.0
            val_ndcg5 = np.mean(all_batch_ndcg5) if all_batch_ndcg5 else 0.0
            val_ndcg10 = np.mean(all_batch_ndcg10) if all_batch_ndcg10 else 0.0
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
            lr_history.append(optimizer.param_groups[0]['lr'])
            val_loss = val_loss / total_samples if total_samples else 0.0
            val_losses.append(val_loss)
            print(f'val_Epoch {epoch + 1}, LR: {current_lr:.2e}, loss: {val_loss:.4f}, '
                  f'AUC: {val_auc:.4f}, MRR: {val_mrr:.4f}, nDCG@5: {val_ndcg5:.4f}, nDCG@10: {val_ndcg10:.4f}')
            torch.cuda.empty_cache()
            save_training_checkpoint(
                'last.pt', epoch, model, topic_embedding, optimizer, scheduler,
                best_val_auc, best_epoch, early_stopping_counter,
                train_losses, val_losses, lr_history, val_auc=val_auc,
            )
            print(f'已保存 last.pt (epoch {epoch + 1})')
            if val_auc > 0.5:
                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    best_epoch = epoch
                    early_stopping_counter = 0
                    save_best_checkpoint('best.pt', epoch, model, topic_embedding, val_auc)
                    print(f'已保存 best.pt (epoch {epoch + 1}, val_auc={val_auc:.4f})')
                else:
                    early_stopping_counter += 1
                    if early_stopping_counter >= patience:
                        print(f'早停触发！最佳 epoch 是 {best_epoch + 1}，最佳验证auc是 {best_val_auc:.4f}')
                        break
    return train_losses, val_losses, best_epoch, lr_history

resume_path = os.environ.get('RESUME_CHECKPOINT', 'last.pt')
if os.environ.get('NO_RESUME', '').lower() in ('1', 'true', 'yes'):
    resume_path = ''
resume_state = None
if resume_path and os.path.exists(resume_path):
    resume_state = load_training_checkpoint(
        resume_path, model, topic_embedding, optimizer, scheduler, device)
elif resume_path:
    print(f'未找到 checkpoint {resume_path}，从头开始训练')

train_losses, val_losses, best_epoch, lr_history = train_model(
    news_index, train_news_publish_time_array, val_news_publish_time_array,
    global_news_dict, topic_to_idx, subtopic_to_idx, model, topic_embedding,
    all_time_windows, val_time_windows, criterion_tr, criterion_ts, optimizer, scheduler,
    epochs=100, resume_state=resume_state)
print('train_losses=',train_losses)
print('val_losses=',val_losses)
print('lr_history=',lr_history)
