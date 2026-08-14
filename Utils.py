import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
import os
from datetime import datetime
import time
import random
import json
from Hypers import *
from collections import defaultdict

def trans2tsp(timestr):
    return int(time.mktime(datetime.strptime(timestr, '%m/%d/%Y %I:%M:%S %p').timetuple()))

def newsample(nnn,ratio):
    if ratio >len(nnn):
        return random.sample(nnn*(ratio//len(nnn)+1),ratio)
    else:
        return random.sample(nnn,ratio)


def caum_parse_click_history(history_str):
    """CAUM parse_user: 保留 history 中最后 MAX_CLICK 条点击（按时间顺序）。"""
    clicks = []
    for click in history_str.split():
        if click:
            clicks.append(click)
    if len(clicks) > MAX_CLICK:
        clicks = clicks[-MAX_CLICK:]
    return clicks


def caum_train_groups(positive_ids, negative_ids):
    """CAUM 训练样本：每个正例一组 [pos, neg×npratio]，并随机打乱位置，避免槽位偏差。"""
    groups = []
    seen_pos = set()
    for pos in positive_ids:
        if pos in seen_pos:
            continue
        seen_pos.add(pos)
        if not negative_ids:
            groups.append(([pos], [1]))
            continue
        negs = newsample(negative_ids, npratio)
        cands = [pos] + negs
        labels = [1] + [0] * len(negs)
        order = list(range(len(cands)))
        random.shuffle(order)
        cands = [cands[i] for i in order]
        labels = [labels[i] for i in order]
        groups.append((cands, labels))
    return groups


def shuffle_train_group(cands, labels):
    """训练时每个 group 打乱候选顺序，消除联合构图中的绝对位置偏差。"""
    order = list(range(len(cands)))
    random.shuffle(order)
    return [cands[i] for i in order], [labels[i] for i in order]


def caum_train_candidates(positive_ids, negative_ids):
    """CAUM get_train_input: 每个正例随机采样 npratio 个负例。"""
    candidate_news = []
    labels = []
    seen = set()
    for pos in positive_ids:
        if pos not in seen:
            candidate_news.append(pos)
            labels.append(1)
            seen.add(pos)
        if not negative_ids:
            continue
        for neg in newsample(negative_ids, npratio):
            if neg not in seen:
                candidate_news.append(neg)
                labels.append(0)
                seen.add(neg)
    if not candidate_news:
        return [], []
    combined = list(zip(candidate_news, labels))
    random.shuffle(combined)
    candidate_news, labels = zip(*combined)
    return list(candidate_news), list(labels)


def caum_test_candidates(positive_ids, negative_ids):
    """CAUM get_test_input: 使用 impression 中的全部正负例。"""
    candidate_news = list(positive_ids) + list(negative_ids)
    labels = [1] * len(positive_ids) + [0] * len(negative_ids)
    return candidate_news, labels


def build_caum_time_windows(path, behaviors_file, news2topic, news2subtopic,
                            time_window_size, slide_step, is_train=True):
    """按 CAUM 采样规则生成时间窗数据（无 CTR 筛选）。"""
    from datetime import datetime

    def parse_time_bucket(time_str):
        return datetime.strptime(time_str, '%m/%d/%Y %I:%M:%S %p').timestamp()

    behavior_path = os.path.join(path, behaviors_file)
    all_lines = []
    with open(behavior_path, 'r') as rd:
        for line in rd:
            parts = line.strip('\n').split('\t')
            if len(parts) < 5:
                continue
            uid, time_str, history, impr = parts[-4], parts[-3], parts[-2], parts[-1]
            all_lines.append((uid, parse_time_bucket(time_str), history, impr))

    if not all_lines:
        return []

    all_lines.sort(key=lambda x: x[1])
    start_time = all_lines[0][1]
    end_time = all_lines[-1][1]
    all_time_windows = []
    current_start = start_time

    while current_start + time_window_size <= end_time:
        current_end = current_start + time_window_size
        active_users = set()
        user_click_news = {}
        user_candidate_news = {}
        user_candidate_news_labels = {}
        user_click_news_topics = {}
        user_click_news_subtopics = {}
        user_candidate_news_topics = {}
        user_candidate_news_subtopics = {}
        user_train_groups = {}
        window_records = []

        for uid, current_time, history, impr in all_lines:
            if not (current_start <= current_time < current_end):
                continue

            positive_ids = []
            negative_ids = []
            for item in impr.split():
                if '-' not in item:
                    continue
                news_id, click_label = item.split('-', 1)
                if click_label == '1':
                    positive_ids.append(news_id)
                else:
                    negative_ids.append(news_id)

            if is_train:
                groups = caum_train_groups(positive_ids, negative_ids)
                if not groups:
                    continue
                candidate_news, labels = [], []
                for cands, labs in groups:
                    candidate_news.extend(cands)
                    labels.extend(labs)
            else:
                groups = []
                candidate_news, labels = caum_test_candidates(positive_ids, negative_ids)

            if not candidate_news or sum(labels) == 0:
                continue

            click_ids = caum_parse_click_history(history)
            click_topics = [news2topic.get(nid, 0) for nid in click_ids]
            click_subtopics = [news2subtopic.get(nid, 0) for nid in click_ids]
            cand_topics = [news2topic.get(nid, 0) for nid in candidate_news]
            cand_subtopics = [news2subtopic.get(nid, 0) for nid in candidate_news]

            record = {
                'uid': uid,
                'event_time': current_time,
                'click_news': click_ids,
                'click_topics': click_topics,
                'click_subtopics': click_subtopics,
                'train_groups': groups if is_train else [],
                'candidate_news': candidate_news,
                'labels': labels,
                'candidate_topics': cand_topics,
                'candidate_subtopics': cand_subtopics,
            }
            window_records.append(record)

            active_users.add(uid)
            if is_train:
                if uid not in user_train_groups:
                    user_train_groups[uid] = []
                user_train_groups[uid].extend(groups)
            user_click_news[uid] = click_ids
            user_click_news_topics[uid] = click_topics
            user_click_news_subtopics[uid] = click_subtopics
            user_candidate_news[uid] = candidate_news
            user_candidate_news_labels[uid] = labels
            user_candidate_news_topics[uid] = cand_topics
            user_candidate_news_subtopics[uid] = cand_subtopics

        if active_users:
            all_time_windows.append({
                'start_time': current_start,
                'end_time': current_end,
                'active_users': active_users,
                'user_click_news': user_click_news,
                'user_candidate_news': user_candidate_news,
                'target': user_candidate_news_labels,
                'user_click_news_topics': user_click_news_topics,
                'user_click_news_subtopics': user_click_news_subtopics,
                'user_candidate_news_topics': user_candidate_news_topics,
                'user_candidate_news_subtopics': user_candidate_news_subtopics,
                'user_click_news_ctr': {},
                'user_candidate_news_ctr': {},
                'user_train_groups': user_train_groups if is_train else {},
                'window_records': window_records,
            })
        current_start += slide_step

    return all_time_windows

def shuffle(pn,labeler,pos):
    index=np.arange(pn.shape[0])
    pn=pn[index]
    labeler=labeler[index]
    pos=pos[index]
    
    for i in range(pn.shape[0]):
        index=np.arange(npratio+1)
        pn[i,:]=pn[i,index]
        labeler[i,:]=labeler[i,index]
    return pn,labeler,pos

def dcg_score(y_true, y_score, k=10):
    order = np.argsort(y_score)[::-1]
    y_true = np.take(y_true, order[:k])
    gains = 2 ** y_true - 1
    discounts = np.log2(np.arange(len(y_true)) + 2)
    return np.sum(gains / discounts)


def ndcg_score(y_true, y_score, k=10):
    best = dcg_score(y_true, y_true, k)
    actual = dcg_score(y_true, y_score, k)
    return actual / best


def mrr_score(y_true, y_score):
    order = np.argsort(y_score)[::-1]
    y_true = np.take(y_true, order)
    rr_score = y_true / (np.arange(len(y_true)) + 1)
    return np.sum(rr_score) / np.sum(y_true)


def evaluate_impression(scores, labels):
    """与 CAUM Utils.evaluate 单条 impression 的计算方式一致。"""
    labels = np.asarray(labels, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.size == 0 or np.sum(labels) == 0:
        return None
    if len(np.unique(labels)) < 2:
        return None
    auc = roc_auc_score(labels, scores)
    mrr = mrr_score(labels, scores)
    ndcg5 = ndcg_score(labels, scores, k=5)
    ndcg10 = ndcg_score(labels, scores, k=10)
    return auc, mrr, ndcg5, ndcg10

def load_matrix(embedding_path,word_dict):
    embedding_matrix = np.zeros((len(word_dict)+1,300))
    have_word=[]
    with open(os.path.join(embedding_path,'glove.840B.300d.txt'),'rb') as f:
        while True:
            l=f.readline()
            if len(l)==0:
                break
            l=l.split()
            word = l[0].decode()
            if word in word_dict:
                index = word_dict[word]
                tp = [float(x) for x in l[1:]]
                embedding_matrix[index]=np.array(tp)
                have_word.append(word)
    return embedding_matrix,have_word

            
def parse_result(predicted_label,test_bound):
    result = []
    for i in range(len(test_bound)):
        s,ed = test_bound[i]
        # predicted_label = np.array(predicted_label)
        # scores = predicted_label[s:ed,0]
        predicted_label = np.array(predicted_label).reshape(-1, 1)  # 将其转换为二维数组，形状为 (n_samples, 1)
        scores = predicted_label[s:ed, 0] 

        scores = (-scores).argsort()
        rank = np.zeros((len(scores),),dtype='int32')
        for j in range(len(scores)):
            rank[scores[j]] = j+1
        rank = json.dumps(rank.tolist())
        rank = ''.join(rank.split(' '))
        line = str(i+1) + ' '+ rank + '\n'
        result.append(line)
        
    with open('prediction.txt','w') as f:
        for i in range(len(result)):
            f.write(result[i])

def construct_graph(time_window_info, active_users, news_index_map, news_publish_time_array, candidate_idx=None):
    user_click_news = time_window_info['user_click_news']
    user_candidate_news = time_window_info['user_candidate_news']
    user_click_news_topics = time_window_info['user_click_news_topics']
    user_click_news_subtopics = time_window_info['user_click_news_subtopics']
    user_candidate_news_topics = time_window_info['user_candidate_news_topics']
    user_candidate_news_subtopics = time_window_info['user_candidate_news_subtopics']
    default_time_tsp = time_window_info['end_time']
    user_event_time = time_window_info.get('user_event_time', {})
    user_click_news_ctr = time_window_info.get('user_click_news_ctr', {})
    user_candidate_news_ctr = time_window_info.get('user_candidate_news_ctr', {})

    max_click_len = max(len(user_click_news[user]) for user in active_users)
    if candidate_idx is not None:
        max_candidate_len = 1
    else:
        max_candidate_len = max(len(user_candidate_news[user]) for user in active_users)

    max_topics = 0
    max_subtopics = 0
    for user in active_users:
        click_topics = user_click_news_topics[user]
        click_subtopics = user_click_news_subtopics[user]
        if candidate_idx is not None:
            cand_topics = user_candidate_news_topics[user]
            cand_subtopics = user_candidate_news_subtopics[user]
            if candidate_idx < len(cand_topics):
                user_topics = set(click_topics) | {cand_topics[candidate_idx]}
                user_subtopics = set(click_subtopics) | {cand_subtopics[candidate_idx]}
            else:
                user_topics = set(click_topics)
                user_subtopics = set(click_subtopics)
        else:
            user_topics = set(click_topics) | set(user_candidate_news_topics[user])
            user_subtopics = set(click_subtopics) | set(user_candidate_news_subtopics[user])
        max_topics = max(max_topics, len(user_topics))
        max_subtopics = max(max_subtopics, len(user_subtopics))

    # 计算全局最大节点数和边数
    max_n_nodes = max_click_len + max_candidate_len + max_topics + max_subtopics
    # print('max_click_len,max_candidate_len,max_topics,max_subtopics:',max_click_len,max_candidate_len,max_topics,max_subtopics)
    max_n_edges = max_topics + max_subtopics + 2

    hypergraphs = {}  # 初始化超图字典

    for user in active_users:
        current_time_tsp = user_event_time.get(user, default_time_tsp)
        click_ids = user_click_news.get(user, [])
        click_ctr_map = user_click_news_ctr.get(user, {})
        candidate_ids = user_candidate_news.get(user, [])
        candidate_ctr_map = user_candidate_news_ctr.get(user, {})
        click_topics = user_click_news_topics.get(user, [])
        click_subtopics = user_click_news_subtopics.get(user, [])

        if candidate_idx is not None:
            if candidate_idx < len(candidate_ids):
                candidate_ids = [candidate_ids[candidate_idx]]
                candidate_topics = [user_candidate_news_topics[user][candidate_idx]]
                candidate_subtopics = [user_candidate_news_subtopics[user][candidate_idx]]
                candidate_ctr_map = {
                    candidate_ids[0]: candidate_ctr_map.get(candidate_ids[0], 0.0)
                }
            else:
                candidate_ids = []
                candidate_topics = []
                candidate_subtopics = []
                candidate_ctr_map = {}
        else:
            candidate_topics = user_candidate_news_topics.get(user, [])
            candidate_subtopics = user_candidate_news_subtopics.get(user, [])

        all_news_ids_for_user = list(click_ids + candidate_ids)
        user_news_ctr = {**click_ctr_map, **candidate_ctr_map}
        all_topics = list(set(click_topics + candidate_topics))
        all_subtopics = list(set(click_subtopics + candidate_subtopics))

        # 生成新的超图，保持三维结构
        adj = np.zeros((max_n_edges, max_n_nodes))
        user_news_weights = {}
        category_news_weights = {topic: [] for topic in all_topics}
        subcategory_news_weights = {subtopic: [] for subtopic in all_subtopics}
        for i, news_id in enumerate(all_news_ids_for_user):
            ctr = user_news_ctr.get(news_id, GLOBAL_NEWS_CTR.get(news_id, 0.0))

            if news_index_map is not None and news_publish_time_array is not None and news_id in news_index_map:
                news_idx_in_publish_array = news_index_map[news_id]
                if news_idx_in_publish_array < len(news_publish_time_array):
                    news_pub_tsp = news_publish_time_array[news_idx_in_publish_array]
                    delta_t_seconds = max(0, current_time_tsp - news_pub_tsp)
                    time_weight = np.exp(-TIME_DECAY_LAMBDA * delta_t_seconds)+1e-8
                else:
                    time_weight = 1e-8  # Fallback if index is out of bounds
            else:
                time_weight = 1e-8  # Fallback if time info is not available
            # 对齐 TCCM/PPSR：时间衰减 + CTR 共同进入超图边权
            ctr_term = float(ctr) if ctr is not None else 0.0
            alpha = CTR_GRAPH_ALPHA if 'CTR_GRAPH_ALPHA' in globals() else 0.0
            weight = (1.0 - alpha) * time_weight + alpha * (ctr_term + 1e-8)
            user_news_weights[news_id] = weight

            # 记录新闻所属类别和子类别（需根据实际数据结构调整索引）
            if i < len(click_topics):
                topic = click_topics[i]
                subtopic = click_subtopics[i]
            elif i < len(click_topics) + len(candidate_topics):
                topic = candidate_topics[i - len(click_topics)]
                subtopic = candidate_subtopics[i - len(click_topics)]
            else:
                topic = subtopic = None

            if topic and topic in category_news_weights:
                category_news_weights[topic].append(weight)
            if subtopic and subtopic in subcategory_news_weights:
                subcategory_news_weights[subtopic].append(weight)

        category_agg_weights = {topic: np.mean(weights) if weights else 0.0
                            for topic, weights in category_news_weights.items()}
        subcategory_agg_weights = {subtopic: np.mean(weights) if weights else 0.0
                               for subtopic, weights in subcategory_news_weights.items()}

        for i, news_id in enumerate(all_news_ids_for_user):
            news_idx_in_all_user_news = i
            weight = user_news_weights[news_id]
            for j, topic in enumerate(all_topics):
                if j < max_topics and news_idx_in_all_user_news < max_click_len + max_candidate_len:
                    adj[j, news_idx_in_all_user_news] = weight
                    cat_agg_weight = category_agg_weights.get(topic, 0.0)
                    adj[j, max_click_len + max_candidate_len + j] = cat_agg_weight

            for j, subtopic in enumerate(all_subtopics):
                if j < max_subtopics and news_idx_in_all_user_news < max_click_len + max_candidate_len:
                    adj[max_topics + j, news_idx_in_all_user_news] = weight
                    subcat_agg_weight = subcategory_agg_weights.get(subtopic, 0.0)
                    adj[max_topics + j, max_click_len + max_candidate_len + max_topics + j] = subcat_agg_weight

            if news_idx_in_all_user_news < max_click_len + max_candidate_len:
                adj[-1, news_idx_in_all_user_news] = weight
                adj[-2, news_idx_in_all_user_news] = 1

        news_weights = torch.tensor([user_news_weights[news_id] for news_id in all_news_ids_for_user],
                                    dtype=torch.float32)

        hypergraphs[user] = {
            'news_ids': all_news_ids_for_user,
            'adj': adj,
            'news_weights': news_weights
        }
        # 从邻接矩阵生成关联矩阵 H
        H = torch.tensor(adj, dtype=torch.float32)  # H is (max_n_edges, max_n_nodes)

        # 生成节点度矩阵 Dv 和边度矩阵 De
        node_degrees = torch.sum(H, dim=0)
        Dv = torch.diag(node_degrees)
        edge_degrees = torch.sum(H, dim=1)
        De = torch.diag(edge_degrees)

        hypergraphs[user]['H'] = H
        hypergraphs[user]['Dv'] = Dv
        hypergraphs[user]['De'] = De

    return hypergraphs


def build_topic_subtopic_tensors(active_users, window_info, topic_to_idx, subtopic_to_idx, candidate_idx=None):
    """构建 topic/subtopic 索引张量；candidate_idx 指定时仅包含点击历史与该候选。"""
    user_click_news_topics = window_info['user_click_news_topics']
    user_click_news_subtopics = window_info['user_click_news_subtopics']
    user_candidate_news_topics = window_info['user_candidate_news_topics']
    user_candidate_news_subtopics = window_info['user_candidate_news_subtopics']

    batch_size = len(active_users)
    max_topics = 0
    max_subtopics = 0
    per_user_topics = []
    per_user_subtopics = []

    for user in active_users:
        click_topics = user_click_news_topics[user]
        click_subtopics = user_click_news_subtopics[user]
        if candidate_idx is not None:
            cand_topics = user_candidate_news_topics[user]
            cand_subtopics = user_candidate_news_subtopics[user]
            if candidate_idx < len(cand_topics):
                topics = list(set(click_topics + [cand_topics[candidate_idx]]))
                subtopics = list(set(click_subtopics + [cand_subtopics[candidate_idx]]))
            else:
                topics = list(set(click_topics))
                subtopics = list(set(click_subtopics))
        else:
            topics = list(set(click_topics + user_candidate_news_topics[user]))
            subtopics = list(set(click_subtopics + user_candidate_news_subtopics[user]))
        per_user_topics.append(topics)
        per_user_subtopics.append(subtopics)
        max_topics = max(max_topics, len(topics))
        max_subtopics = max(max_subtopics, len(subtopics))

    batch_topics = torch.zeros((batch_size, max_topics), dtype=torch.long)
    batch_subtopics = torch.zeros((batch_size, max_subtopics), dtype=torch.long)
    for i, (topics, subtopics) in enumerate(zip(per_user_topics, per_user_subtopics)):
        for j, topic in enumerate(topics):
            batch_topics[i, j] = topic_to_idx.get(topic, 0)
        for j, subtopic in enumerate(subtopics):
            batch_subtopics[i, j] = subtopic_to_idx.get(subtopic, 0)

    return batch_topics, batch_subtopics, max_topics, max_subtopics


def build_prior_user_repr_batch(real_uids, accumulated_user_reprs, device):
    """从跨窗累积字典构造 batch 先验用户表示。"""
    if not USE_CROSS_WINDOW_REPR or not real_uids or not accumulated_user_reprs:
        return None, None
    priors = []
    has_prior = []
    for uid in real_uids:
        if uid in accumulated_user_reprs:
            priors.append(
                accumulated_user_reprs[uid].detach().clone().to(device=device, dtype=torch.float32)
            )
            has_prior.append(True)
        else:
            priors.append(torch.zeros(400, device=device))
            has_prior.append(False)
    prior_tensor = torch.stack(priors, dim=0)
    prior_mask = torch.tensor(has_prior, device=device, dtype=torch.bool)
    return prior_tensor, prior_mask


def fuse_prior_into_clicks(clicked_feats, prior_user_reprs, prior_mask):
    """将跨窗累积兴趣注入点击特征（forward 时使用）。"""
    if prior_user_reprs is None or prior_mask is None or not prior_mask.any():
        return clicked_feats
    blend = PRIOR_REPR_BLEND
    prior = prior_user_reprs.detach().to(device=clicked_feats.device, dtype=clicked_feats.dtype)
    prior_exp = prior.unsqueeze(1).expand_as(clicked_feats)
    mask = prior_mask.view(-1, 1, 1).to(dtype=clicked_feats.dtype)
    return clicked_feats * (1.0 - mask * blend) + prior_exp * (mask * blend)


def _to_hyper_tensor(x):
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x).float()
    if isinstance(x, torch.Tensor):
        return x.float()
    return torch.tensor(x, dtype=torch.float32)


def stack_hypergraph_batch(hypergraphs, active_users, max_click_len, max_candidate_len,
                           max_topics, max_subtopics, device):
    n_nodes = max_click_len + max_candidate_len + max_topics + max_subtopics
    batch_adjs, batch_Hs, batch_Dvs, batch_Des, batch_weight = [], [], [], [], []
    for user in active_users:
        batch_adjs.append(_to_hyper_tensor(hypergraphs[user]['adj']).clone().detach())
        batch_Hs.append(_to_hyper_tensor(hypergraphs[user]['H']).clone().detach())
        batch_Dvs.append(_to_hyper_tensor(hypergraphs[user]['Dv']).clone().detach())
        batch_Des.append(_to_hyper_tensor(hypergraphs[user]['De']).clone().detach())
        w = _to_hyper_tensor(hypergraphs[user]['news_weights']).clone().detach()
        batch_weight.append(F.pad(w, (0, n_nodes - w.size(0))))
    return (
        torch.stack(batch_adjs).to(device),
        torch.stack(batch_Hs).to(device),
        torch.stack(batch_Dvs).to(device),
        torch.stack(batch_Des).to(device),
        torch.stack(batch_weight).to(device),
    )


GLOBAL_NEWS_CTR = {}


def set_global_news_ctr(ctr_dict):
    global GLOBAL_NEWS_CTR
    GLOBAL_NEWS_CTR.clear()
    if ctr_dict:
        GLOBAL_NEWS_CTR.update(ctr_dict)


def build_news_ctr_map(behaviors_paths):
    """全局 news_id -> CTR（clicks/imps）。"""
    from collections import defaultdict
    clicks = defaultdict(int)
    imps = defaultdict(int)
    for path in behaviors_paths:
        if not os.path.exists(path):
            continue
        with open(path, 'r') as f:
            for line in f:
                parts = line.strip('\n').split('\t')
                if len(parts) < 5:
                    continue
                for item in parts[-1].split():
                    if '-' not in item:
                        continue
                    nid, lab = item.split('-', 1)
                    imps[nid] += 1
                    if lab == '1':
                        clicks[nid] += 1
    return {nid: (clicks[nid] / imps[nid] if imps[nid] > 0 else 0.0) for nid in imps}


def build_news_pop_buckets(behaviors_paths, n_pop=5):
    """从 behaviors 统计全局点击量并分桶，对齐 PPSR clickNum buckets。"""
    from collections import defaultdict
    click_cnt = defaultdict(int)
    for path in behaviors_paths:
        if not os.path.exists(path):
            continue
        with open(path, 'r') as f:
            for line in f:
                parts = line.strip('\n').split('\t')
                if len(parts) < 5:
                    continue
                impr = parts[-1]
                for item in impr.split():
                    if '-' not in item:
                        continue
                    nid, lab = item.split('-', 1)
                    if lab == '1':
                        click_cnt[nid] += 1
    if not click_cnt:
        return {}
    counts = np.array(list(click_cnt.values()), dtype=np.float64)
    # 分位数分桶：0..n_pop-1
    quantiles = np.linspace(0, 100, n_pop + 1)[1:-1]
    edges = np.percentile(counts, quantiles) if len(counts) >= n_pop else np.array([])
    buckets = {}
    for nid, c in click_cnt.items():
        if edges.size == 0:
            buckets[nid] = 0
        else:
            buckets[nid] = int(np.searchsorted(edges, c, side='right'))
            buckets[nid] = min(max(buckets[nid], 0), n_pop - 1)
    return buckets


def get_batch_pop_ids(active_users, window_info, news_pop_buckets, candidate_idx=None, n_pop=5, device='cpu'):
    """构造 batch 流行度分桶 id，形状 [B]（单候选）或 [B, N_cand]。"""
    user_cands = window_info['user_candidate_news']
    if candidate_idx is not None:
        ids = []
        for user in active_users:
            cands = user_cands.get(user, [])
            nid = cands[candidate_idx] if candidate_idx < len(cands) else None
            ids.append(news_pop_buckets.get(nid, 0) if nid else 0)
        return torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(1)
    max_n = max(len(user_cands.get(u, [])) for u in active_users)
    mat = torch.zeros((len(active_users), max_n), dtype=torch.long, device=device)
    for i, user in enumerate(active_users):
        for j, nid in enumerate(user_cands.get(user, [])):
            mat[i, j] = news_pop_buckets.get(nid, 0)
    return mat


def score_candidates_isolated(model, topic_embedding, co_clicked_per_cand, co_candidate_vecs,
                              window_info, active_users, news_index, publish_time_array,
                              topic_to_idx, subtopic_to_idx, max_click_len, max_candidate_len, device,
                              prior_user_reprs=None, prior_mask=None, news_pop_buckets=None):
    """
    对每个候选新闻独立打分，避免候选间通过 x 或超图节点互相泄露信息。
    co_clicked_per_cand: [B, N_cand, N_click, 400]
    co_candidate_vecs:   [B, N_cand, 400]
    返回: scores [B, N_cand], user_reprs [B, 400]
    """
    score_list = []
    user_repr_list = []
    for c in range(co_candidate_vecs.size(1)):
        batch_topics, batch_subtopics, max_topics, max_subtopics = build_topic_subtopic_tensors(
            active_users, window_info, topic_to_idx, subtopic_to_idx, candidate_idx=c)
        batch_topics = batch_topics.to(device)
        batch_subtopics = batch_subtopics.to(device)
        batch_topics, batch_subtopics = topic_embedding(batch_topics, batch_subtopics)

        clicked_feats = co_clicked_per_cand[:, c, :, :]
        clicked_feats = fuse_prior_into_clicks(clicked_feats, prior_user_reprs, prior_mask)
        cand_vec = co_candidate_vecs[:, c:c + 1, :]
        user_features = torch.cat([clicked_feats, batch_topics, batch_subtopics], dim=1)
        x = torch.cat([user_features, cand_vec], dim=1)

        hypergraphs = construct_graph(
            window_info, active_users, news_index, publish_time_array, candidate_idx=c)
        batch_adjs, batch_Hs, batch_Dvs, batch_Des, batch_weight = stack_hypergraph_batch(
            hypergraphs, active_users, max_click_len, 1, max_topics, max_subtopics, device)

        pop_ids = None
        if USE_POPULARITY_GATE and news_pop_buckets is not None:
            pop_ids = get_batch_pop_ids(
                active_users, window_info, news_pop_buckets, candidate_idx=c,
                n_pop=N_POP_BUCKETS, device=device)
        score, user_repr, _ = model(
            cand_vec, x, batch_adjs, batch_Hs, batch_Dvs, batch_Des, batch_weight, pop_ids=pop_ids)
        score_list.append(score)
        user_repr_list.append(user_repr)
    return torch.cat(score_list, dim=1), torch.stack(user_repr_list, dim=1).mean(dim=1)


def score_candidates_joint(model, topic_embedding, co_clicked_per_cand, co_candidate_vecs,
                           window_info, active_users, news_index, publish_time_array,
                           topic_to_idx, subtopic_to_idx, max_click_len, max_candidate_len, device,
                           prior_user_reprs=None, prior_mask=None, news_pop_buckets=None):
    """所有候选一次性建图并打分（更快；候选在超图中可能互相交互）。"""
    batch_topics, batch_subtopics, max_topics, max_subtopics = build_topic_subtopic_tensors(
        active_users, window_info, topic_to_idx, subtopic_to_idx, candidate_idx=None)
    batch_topics = batch_topics.to(device)
    batch_subtopics = batch_subtopics.to(device)
    batch_topics, batch_subtopics = topic_embedding(batch_topics, batch_subtopics)

    clicked_feats = co_clicked_per_cand.mean(dim=1)
    clicked_feats = fuse_prior_into_clicks(clicked_feats, prior_user_reprs, prior_mask)
    cand_vec = co_candidate_vecs
    user_features = torch.cat([clicked_feats, batch_topics, batch_subtopics], dim=1)
    x = torch.cat([user_features, cand_vec], dim=1)

    hypergraphs = construct_graph(
        window_info, active_users, news_index, publish_time_array, candidate_idx=None)
    batch_adjs, batch_Hs, batch_Dvs, batch_Des, batch_weight = stack_hypergraph_batch(
        hypergraphs, active_users, max_click_len, max_candidate_len, max_topics, max_subtopics, device)

    pop_ids = None
    if USE_POPULARITY_GATE and news_pop_buckets is not None:
        pop_ids = get_batch_pop_ids(
            active_users, window_info, news_pop_buckets, candidate_idx=None,
            n_pop=N_POP_BUCKETS, device=device)
        # pad / trim to cand_vec length
        n_cand = cand_vec.size(1)
        if pop_ids.size(1) < n_cand:
            pad = torch.zeros(pop_ids.size(0), n_cand - pop_ids.size(1), dtype=torch.long, device=device)
            pop_ids = torch.cat([pop_ids, pad], dim=1)
        else:
            pop_ids = pop_ids[:, :n_cand]
    scores, user_repr, _ = model(
        cand_vec, x, batch_adjs, batch_Hs, batch_Dvs, batch_Des, batch_weight, pop_ids=pop_ids)
    return scores, user_repr


def score_candidates(model, topic_embedding, co_clicked_per_cand, co_candidate_vecs,
                     window_info, active_users, news_index, publish_time_array,
                     topic_to_idx, subtopic_to_idx, max_click_len, max_candidate_len, device,
                     joint_scoring=None, prior_user_reprs=None, prior_mask=None, news_pop_buckets=None):
    if joint_scoring is None:
        joint_scoring = JOINT_CANDIDATE_SCORING
    if joint_scoring:
        return score_candidates_joint(
            model, topic_embedding, co_clicked_per_cand, co_candidate_vecs,
            window_info, active_users, news_index, publish_time_array,
            topic_to_idx, subtopic_to_idx, max_click_len, max_candidate_len, device,
            prior_user_reprs, prior_mask, news_pop_buckets)
    return score_candidates_isolated(
        model, topic_embedding, co_clicked_per_cand, co_candidate_vecs,
        window_info, active_users, news_index, publish_time_array,
        topic_to_idx, subtopic_to_idx, max_click_len, max_candidate_len, device,
        prior_user_reprs, prior_mask, news_pop_buckets)


# def construct_graph(time_window_info,active_users, news_index_map, news_publish_time_array):
#     user_click_news = time_window_info['user_click_news']
#     user_candidate_news = time_window_info['user_candidate_news']
#     user_click_news_topics = time_window_info['user_click_news_topics']
#     user_click_news_subtopics = time_window_info['user_click_news_subtopics']
#     user_candidate_news_topics = time_window_info['user_candidate_news_topics']
#     user_candidate_news_subtopics = time_window_info['user_candidate_news_subtopics']
#     current_time_tsp = time_window_info['end_time']  # 当前时间，使用时间窗口的结束时间 (秒)
#     user_click_news_ctr = time_window_info.get('user_click_news_ctr', {})
#     user_candidate_news_ctr = time_window_info.get('user_candidate_news_ctr', {})
#
#     # 计算当前时间窗的最大值
#     max_click_len = 0
#     max_candidate_len = max(len(user_candidate_news[user]) for user in active_users)
#
#     # 计算每个用户的最大 topic 和 subtopic 数量
#     max_topics = 0
#     max_subtopics = 0
#     for user in active_users:
#         user_topics = set(user_candidate_news_topics[user])
#         user_subtopics = set(user_candidate_news_subtopics[user])
#         max_topics = max(max_topics, len(user_topics))
#         max_subtopics = max(max_subtopics, len(user_subtopics))
#
#     # 计算全局最大节点数和边数
#     max_n_nodes = max_click_len + max_candidate_len + max_topics + max_subtopics
#     # print('max_click_len,max_candidate_len,max_topics,max_subtopics:',max_click_len,max_candidate_len,max_topics,max_subtopics)
#     max_n_edges = max_topics + max_subtopics + 2
#
#     hypergraphs = {}  # 初始化超图字典
#
#     for user in active_users:
#         click_ids = user_click_news.get(user, [])
#         # 提取预计算的权重和CTR
#         click_ctr_map = user_click_news_ctr.get(user, {})
#         candidate_ids = user_candidate_news.get(user, [])
#         candidate_ctr_map = user_candidate_news_ctr.get(user, {})
#         all_news_ids_for_user = list(click_ids + candidate_ids)
#         user_news_ctr = {**click_ctr_map, **candidate_ctr_map}  # 合并CTR数据
#
#         click_topics = user_click_news_topics.get(user, [])
#         click_subtopics = user_click_news_subtopics.get(user, [])
#         candidate_topics = user_candidate_news_topics.get(user, [])
#         candidate_subtopics = user_candidate_news_subtopics.get(user, [])
#         all_topics = list(set(click_topics + candidate_topics))
#         all_subtopics = list(set(click_subtopics + candidate_subtopics))
#
#         # 生成新的超图，保持三维结构
#         adj = np.zeros((max_n_edges, max_n_nodes))
#         user_news_weights = {}
#         category_news_weights = {topic: [] for topic in all_topics}
#         subcategory_news_weights = {subtopic: [] for subtopic in all_subtopics}
#         for i, news_id in enumerate(all_news_ids_for_user):
#             news_idx_in_all_user_news = i
#             ctr = user_news_ctr.get(news_id, 0.0)  # 获取CTR值
#
#             if news_index_map is not None and news_publish_time_array is not None and news_id in news_index_map:
#                 news_idx_in_publish_array = news_index_map[news_id]
#                 if news_idx_in_publish_array < len(news_publish_time_array):
#                     news_pub_tsp = news_publish_time_array[news_idx_in_publish_array]
#                     delta_t_seconds = max(0, current_time_tsp - news_pub_tsp)
#                     time_weight = np.exp(-TIME_DECAY_LAMBDA * delta_t_seconds)+1e-8
#                 else:
#                     time_weight = 1e-8  # Fallback if index is out of bounds
#             else:
#                 time_weight = 1e-8  # Fallback if time info is not available
#             # time_weight=0.5 + 0.5 * (1 / (1 + np.exp(-5 * time_weight)))
#             # ctr_weight = 0.5 + 0.5 * (1 / (1 + np.exp(-5 * (ctr+1e-8))))
#             weight = time_weight
#             #weight=_scale_weights(weight)
#             # 记录新闻所属类别和子类别（需根据实际数据结构调整索引）
#             if i < len(click_topics):
#                 topic = click_topics[i]
#                 subtopic = click_subtopics[i]
#             elif i < len(click_topics) + len(candidate_topics):
#                 topic = candidate_topics[i - len(click_topics)]
#                 subtopic = candidate_subtopics[i - len(click_topics)]
#             else:
#                 topic = subtopic = None
#
#             if topic and topic in category_news_weights:
#                 category_news_weights[topic].append(weight)
#             if subtopic and subtopic in subcategory_news_weights:
#                 subcategory_news_weights[subtopic].append(weight)  # 新增子类别权重收集
#
#             # 第二步：计算类别和子类别聚合权重
#         category_agg_weights = {topic: np.mean(weights) if weights else 0.0
#                             for topic, weights in category_news_weights.items()}
#         subcategory_agg_weights = {subtopic: np.mean(weights) if weights else 0.0
#                                for subtopic, weights in subcategory_news_weights.items()}  # 新增子类别聚合
#
#     # 第三步：构建超边（使用聚合权重更新类别和子类别节点）
#         for i, news_id in enumerate(all_news_ids_for_user):
#             news_idx_in_all_user_news = i
#             for j, topic in enumerate(all_topics):
#                 if j < max_topics and news_idx_in_all_user_news < max_click_len + max_candidate_len:
#                     adj[ j, news_idx_in_all_user_news] = weight
#                     cat_agg_weight = category_agg_weights.get(topic, 0.0)
#                     adj[j, max_click_len + max_candidate_len + j] = cat_agg_weight
#
#             for j, subtopic in enumerate(all_subtopics):
#                 if j < max_subtopics and news_idx_in_all_user_news < max_click_len + max_candidate_len:
#                     adj[max_topics + j, news_idx_in_all_user_news] = weight
#                     subcat_agg_weight = subcategory_agg_weights.get(subtopic, 0.0)
#                     adj[max_topics + j, max_click_len + max_candidate_len + max_topics + j] = subcat_agg_weight
#
#             if news_idx_in_all_user_news < max_click_len + max_candidate_len:
#                 adj[ -1, news_idx_in_all_user_news] = weight
#                 adj[ -2, news_idx_in_all_user_news] = 1
#             user_news_weights[news_id] = weight
#
#         news_weights = torch.tensor([user_news_weights[news_id] for news_id in all_news_ids_for_user],
#                                     dtype=torch.float32)
#
#         hypergraphs[user] = {
#             'news_ids': all_news_ids_for_user,
#             'adj': adj,
#             'news_weights': news_weights
#         }
#         # 从邻接矩阵生成关联矩阵 H
#         H = torch.tensor(adj, dtype=torch.float32)  # H is (max_n_edges, max_n_nodes)
#
#         # 生成节点度矩阵 Dv 和边度矩阵 De
#         node_degrees = torch.sum(H, dim=0)
#         Dv = torch.diag(node_degrees)
#         edge_degrees = torch.sum(H, dim=1)
#         De = torch.diag(edge_degrees)
#
#         hypergraphs[user]['H'] = H
#         hypergraphs[user]['Dv'] = Dv
#         hypergraphs[user]['De'] = De
#
#     return hypergraphs


def _scale_weights( weights, target_min=0.5, target_max=1.0):
    """
    将单个数值或数组映射到指定区间[target_min, target_max]，支持标量输入
    """
    # 处理单个数值输入（转换为数组）
    is_scalar = False
    if np.isscalar(weights):
        is_scalar = True
        weights = np.array([weights], dtype=np.float64)
    else:
        weights = np.array(weights, dtype=np.float64)

    # 检查并处理无效值(NaN/Inf)
    valid_mask = np.isfinite(weights)
    if not np.any(valid_mask):
        # 所有值无效时返回目标最小值（或根据需求调整）
        result = np.full_like(weights, target_min)
    else:
        valid_weights = weights[valid_mask]
        x_min, x_max = np.min(valid_weights), np.max(valid_weights)

        # 处理值域为0的极端情况
        epsilon = 1e-10
        denominator = x_max - x_min
        if abs(denominator) < epsilon:
            # 值域过小时，统一映射为target_min
            result = np.full_like(weights, target_min)
        else:
            alpha = (target_max - target_min) / denominator
            beta = target_min - alpha * x_min
            scaled = alpha * valid_weights + beta
            result = np.full_like(weights, np.nan)
            result[valid_mask] = scaled

    # 强制裁剪到目标区间
    result = np.clip(result, target_min, target_max)

    # 处理浮点精度问题
    result = np.round(result, decimals=8)

    # 若输入为标量，返回单个值
    if is_scalar:
        return float(result[0])
    return result

def trans2tsp(time_str):
    return int(time.mktime(datetime.strptime(time_str, '%m/%d/%Y %I:%M:%S %p').timetuple()))

anchor = trans2tsp('11/02/2019 11:59:59 PM')

def parse_time_bucket(date):
    tsp = trans2tsp(date)
    tsp = tsp - anchor
    tsp = tsp // 3600
    return tsp