"""Minimal repro for double-backward crash (no main.py import)."""
import os
import torch
import torch.nn.functional as F
from nltk.tokenize import word_tokenize

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

from Hypers import *
from Utils import *
from Preprocessing import read_news, get_doc_input, load_matrix
from Generator import *
from Models import create_model, TopicEmbedding
import new_data_generation_train as tr


def build_global_news_dict(word_dict):
    global_news_dict = {}
    for _news_tsv in ("/data/lc/MINDsmall_train/news.tsv", "/data/lc/MINDsmall_dev/news.tsv"):
        with open(_news_tsv) as f:
            for line in f:
                cols = line.strip("\n").split("\t")
                if len(cols) < 4:
                    continue
                news_id = cols[0]
                if news_id in global_news_dict:
                    continue
                tokens = word_tokenize(cols[3].lower())
                token_ids = [word_dict.get(w, 0) for w in tokens[:MAX_TITLE]]
                token_ids += [0] * (MAX_TITLE - len(token_ids))
                global_news_dict[news_id] = token_ids
    return global_news_dict


def flatten_window_record_samples(window_info):
    samples = []
    for rec in window_info.get("window_records", []):
        for cands, labels in rec.get("train_groups", []):
            samples.append((rec, cands, labels))
    return samples


def build_record_batch_window_info(parent_window, records, cand_lists, label_lists):
    keys = list(range(len(records)))
    user_event_time = {}
    if USE_SESSION_EVENT_TIME:
        for i, rec in enumerate(records):
            user_event_time[i] = rec["event_time"]
    batch_window = {
        "start_time": parent_window["start_time"],
        "end_time": parent_window["end_time"],
        "user_event_time": user_event_time,
        "user_click_news": {},
        "user_click_news_topics": {},
        "user_click_news_subtopics": {},
        "user_candidate_news": {},
        "user_candidate_news_topics": {},
        "user_candidate_news_subtopics": {},
        "target": {},
    }
    for i, (rec, cands, labels) in enumerate(zip(records, cand_lists, label_lists)):
        batch_window["user_click_news"][i] = rec["click_news"]
        batch_window["user_click_news_topics"][i] = rec["click_topics"]
        batch_window["user_click_news_subtopics"][i] = rec["click_subtopics"]
        batch_window["user_candidate_news"][i] = cands
        batch_window["user_candidate_news_topics"][i] = [news_vert.get(nid, 0) for nid in cands]
        batch_window["user_candidate_news_subtopics"][i] = [news_subvert.get(nid, 0) for nid in cands]
        batch_window["target"][i] = labels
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
                batch_clicks[i, j, : len(title_tokens)] = torch.tensor(title_tokens)
        for j, news_id in enumerate(user_candidate_news[user]):
            if news_id in global_news_dict:
                title_tokens = global_news_dict[news_id]
                batch_candidates[i, j, : len(title_tokens)] = torch.tensor(title_tokens)
        batch_targets.append(torch.tensor(target[user], dtype=torch.float32))
    return batch_clicks, batch_candidates, batch_targets, max_click_len, max_candidate_len


def caum_softmax_loss(outputs, batch_targets):
    del batch_targets
    if outputs.size(0) == 0:
        return torch.tensor(0.0, device=outputs.device, requires_grad=True)
    target = torch.zeros(outputs.size(0), dtype=torch.long, device=outputs.device)
    return F.cross_entropy(outputs, target)


def run_step(model, news_encoder, topic_embedding, optimizer, accumulated, wi, chunk, news_vert, news_subvert):
    records = [r for r, _, _ in chunk]
    cand_lists = [c for _, c, _ in chunk]
    label_lists = [l for _, _, l in chunk]
    real_uids = [r["uid"] for r in records]
    batch_window, active_users = build_record_batch_window_info(wi, records, cand_lists, label_lists)
    batch_clicks, batch_candidates, batch_targets, mcl, mcd = build_batch_tensors(
        active_users,
        batch_window["user_click_news"],
        batch_window["user_candidate_news"],
        batch_window["target"],
        global_news_dict,
    )
    batch_clicks = batch_clicks.to(device)
    batch_candidates = batch_candidates.to(device)
    padded_targets = [F.pad(t, (0, mcd - t.size(0))) for t in batch_targets]
    batch_targets_t = torch.stack(padded_targets).to(device)

    co_clicked_per_cand, co_candidate_vecs = news_encoder(batch_clicks, batch_candidates)
    prior_user_reprs, prior_mask = build_prior_user_repr_batch(real_uids, accumulated, device)
    outputs, user_reprs = score_candidates(
        model,
        topic_embedding,
        co_clicked_per_cand,
        co_candidate_vecs,
        batch_window,
        active_users,
        news_index,
        train_news_publish_time_array,
        topic_to_idx,
        subtopic_to_idx,
        mcl,
        mcd,
        device,
        joint_scoring=TRAIN_JOINT_SCORING,
        prior_user_reprs=prior_user_reprs,
        prior_mask=prior_mask,
    )
    with torch.no_grad():
        for idx, uid in enumerate(real_uids):
            ut = user_reprs[idx].detach().cpu()
            if uid in accumulated:
                u = accumulated[uid]
                w_sim = torch.clamp(F.cosine_similarity(ut, u, dim=0), min=0.0)
                accumulated[uid] = (w_sim * ut + (1 - w_sim) * u).clone()
            else:
                accumulated[uid] = ut.clone()

    n_cand = outputs.size(1)
    outputs = outputs[:, :n_cand]
    batch_targets_t = batch_targets_t[:, :n_cand]
    loss = caum_softmax_loss(outputs, batch_targets_t)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item(), prior_mask.sum().item() if prior_mask is not None else 0, len(real_uids)


news, news_index, category_dict, subcategory_dict, word_dict, content_dict, entity_dict, _, _ = read_news("/data/lc")
news_info, news_vert, news_subvert = get_doc_input(
    news, news_index, category_dict, subcategory_dict, word_dict, content_dict, entity_dict
)
global_news_dict = build_global_news_dict(word_dict)
title_word_embedding_matrix, _ = load_matrix("/data/lc", word_dict)
config_train = {
    "day": 3600 * 24 * 2,
    "data_root_path": "/data/lc/MINDsmall_train",
    "popularity_path": "/data/llc",
    "behaviors_file": "behaviors.tsv",
}
dg_train = tr.DataGeneration(config_train, news_index)
train_news_publish_time_array = dg_train.news_publish_time
uc_train = tr.UserContent(dg_train, news_vert, news_subvert)
all_time_windows = uc_train.load_saved_time_windows("all_time_windows_caum.pkl")
topic_to_idx = {t: idx for idx, t in enumerate(set(news_vert.values()))}
subtopic_to_idx = {s: idx for idx, s in enumerate(set(news_subvert.values()))}

model, news_encoder, _ = create_model(title_word_embedding_matrix, 2)
model.to(device)
model.train()
topic_embedding = TopicEmbedding(len(topic_to_idx), len(subtopic_to_idx)).to(device)
topic_embedding.train()
optimizer = torch.optim.Adam(list(model.parameters()) + list(topic_embedding.parameters()), lr=5e-5)

accumulated = {}
batch_size = 32
for widx in [0, 1]:
    wi = all_time_windows[widx]
    samples = flatten_window_record_samples(wi)
    print(f"window {widx}: {len(samples)} samples")
    end = len(samples) if widx == 0 else batch_size
    for bi, i in enumerate(range(0, end, batch_size)):
        chunk = samples[i : i + batch_size]
        try:
            loss, n_prior, n = run_step(
                model, news_encoder, topic_embedding, optimizer, accumulated, wi, chunk, news_vert, news_subvert
            )
        except RuntimeError as exc:
            print(f"FAIL window={widx} batch={bi}: {exc}")
            raise
        if widx == 0 and bi in (0, 1, 50, 100, 200, 400):
            print(f"  w0 batch {bi}: loss={loss:.4f}, acc={len(accumulated)}")
        if widx == 1 and bi == 0:
            print(f"  w1 batch 0: loss={loss:.4f}, prior={n_prior}/{n}, acc={len(accumulated)}")
print("SUCCESS")
