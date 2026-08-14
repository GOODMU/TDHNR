from Hypers import *
from Utils import *
from nltk.tokenize import word_tokenize
import json
import torch
import torch.nn as nn
import torch.nn.functional as F


def read_news(data_root_path):
    news = {}
    news_index = {}
    index = 1
    word_dict = {}
    word_index = 1
    content_count = {}
    content_dict = {}
    content_index = 1
    entity_dict = {}
    entity_index = 1
    category_dict = {}
    category_index = 0
    subcategory_dict = {}
    subcategory_index = 0

    # 与 PPSR 一致：合并 train+dev 新闻，避免词表/索引缺漏
    for path in ['MINDsmall_train', 'MINDsmall_dev']:
        news_tsv = os.path.join(data_root_path, path, 'news.tsv')
        if not os.path.exists(news_tsv):
            continue
        with open(news_tsv, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        for line in lines:
            splited = line.strip('\n').split('\t')
            if len(splited) >= 8:
                doc_id, vert, subvert, title, abstract, url, entity, _ = splited[:8]
            elif len(splited) == 7:
                doc_id, vert, subvert, title, abstract, url, entity = splited
                _ = None

            entity = json.loads(entity.replace('""""', '"').replace('""', '"').strip('"'))

            if doc_id in news_index:
                continue

            news_index[doc_id] = index
            index += 1

            title = word_tokenize(title.lower())
            abstract = abstract.lower().split()[:MAX_CONTENT]
            entity = [e['WikidataId'] for e in entity]

            news[doc_id] = [vert, subvert, title, entity, abstract]

            for word in title:
                if word not in word_dict:
                    word_dict[word] = word_index
                    word_index += 1

            for word in abstract:
                if word not in content_count:
                    content_count[word] = 0
                content_count[word] += 1

            for e in entity:
                if e not in entity_dict:
                    entity_dict[e] = entity_index
                    entity_index += 1

            if vert not in category_dict:
                category_dict[vert] = category_index
                category_index += 1

            if subvert not in subcategory_dict:
                subcategory_dict[subvert] = subcategory_index
                subcategory_index += 1

    for word in content_count:
        if content_count[word] < 3:
            continue
        content_dict[word] = content_index
        content_index += 1

    n_topic=len(category_dict)
    n_subtopic=len(subcategory_dict)

    # print("Category dictionary keys:", list(category_dict.keys()))
    # print("Number of categories:", len(category_dict))

    return news, news_index, category_dict, subcategory_dict, word_dict, content_dict, entity_dict,n_topic, n_subtopic

def get_doc_input(news, news_index, category_dict, subcategory_dict, word_dict, content_dict, entity_dict):
    news_num = len(news) + 1
    news_title = np.zeros((news_num, MAX_TITLE), dtype='int32')
    news_entity = np.zeros((news_num, MAX_ENTITY), dtype='int32')
    news_content = np.zeros((news_num, MAX_CONTENT), dtype='int32')
    news_vert_emb = np.zeros((news_num,), dtype='int32')
    news_subvert_emb = np.zeros((news_num,), dtype='int32')

    # 初始化新闻到类别和子类别ID的映射
    news2topic = {0: 0}  # 默认值为0
    news2subtopic = {0: 0}  # 默认值为0

    for key in news:
        vert, subvert, title, entity, content = news[key]
        doc_index = news_index[key]

        # 构建新闻ID到类别ID的映射
        news2topic[key] = category_dict.get(vert, 0)
        # 构建新闻ID到子类别ID的映射
        news2subtopic[key] = subcategory_dict.get(subvert, 0)

        # 获取类别和子类别ID
        topic_id = category_dict[vert]
        subtopic_id = subcategory_dict[subvert]

        for word_id in range(min(MAX_TITLE, len(title))):
            news_title[doc_index, word_id] = word_dict[title[word_id]]

        for entity_id in range(min(MAX_ENTITY, len(entity))):
            news_entity[doc_index, entity_id] = entity_dict[entity[entity_id]]

        for content_id in range(min(MAX_CONTENT, len(content))):
            if content[content_id] in content_dict:
                news_content[doc_index, content_id] = content_dict[content[content_id]]

    news_info_dict = {}
    for key in news:
        doc_index = news_index[key]
        # news_info = np.concatenate([
        #     news_title[doc_index],
        #     news_vert_emb[doc_index].reshape((-1,)),
        #     news_subvert_emb[doc_index].reshape((-1,))
        # ], axis=-1)
        news_info=news_title[doc_index]
        news_info_dict[doc_index] = news_info

    return news_info_dict,news2topic, news2subtopic

def read_train_clickhistory(news_index, data_root_path, filename):
    lines = []
    with open(os.path.join(data_root_path, filename)) as f:
        lines = f.readlines()

    sessions = []
    for i in range(len(lines)):
        _, uid, eventime, click, imps = lines[i].strip().split('\t')
        if click == '':
            clikcs = []
        else:
            clikcs = click.split()
        true_click = []
        for click in clikcs:
            if not click in news_index:
                continue
            true_click.append(click)
        pos = []
        neg = []
        for imp in imps.split():
            docid, label = imp.split('-')
            if label == '1':
                pos.append(docid)
            else:
                neg.append(docid)
        sessions.append([true_click, pos, neg])
    return sessions


def read_test_clickhistory(news_index, data_root_path, filename):
    lines = []
    with open(os.path.join(data_root_path, filename)) as f:
        for i in range(200000):
            l = f.readline()
            lines.append(l)

    sessions = []
    for i in range(len(lines)):
        _, uid, eventime, click, imps = lines[i].strip().split('\t')
        if click == '':
            clikcs = []
        else:
            clikcs = click.split()
        true_click = []
        for click in clikcs:
            if not click in news_index:
                continue
            true_click.append(click)
        pos = []
        neg = []
        for imp in imps.split():
            docid, label = imp.split('-')
            if label == '1':
                pos.append(docid)
            else:
                neg.append(docid)
        sessions.append([true_click, pos, neg])
    return sessions


def read_test_clickhistory_noclk(news_index, data_root_path, filename):
    lines = []
    with open(os.path.join(data_root_path, filename)) as f:
        lines = f.readlines()
    sessions = []
    for i in range(len(lines)):
        _, uid, eventime, click, imps = lines[i].strip().split('\t')
        if click == '':
            clicks = []
        else:
            clicks = click.split()
        true_click = []
        for j in range(len(clicks)):
            click = clicks[j]
            # assert click in news_index
            # true_click.append(click)
            if click in news_index:
                true_click.append(click)
            else:
                print(f"警告: 新闻索引 {click} 不在 news_index 中，已跳过。")
        pos = []
        neg = []
        for imp in imps.split():
            docid, label = imp.split('-')
            if label == '1':
                pos.append(docid)
            else:
                neg.append(docid)
        # for imp in imps.split():
        #     pos.append(imp)
        sessions.append([true_click, pos, neg])
    return sessions


# 构建用户点击序列
def parse_user(news_index, session):
    user_num = len(session)
    user = {'click': np.zeros((user_num, MAX_CLICK), dtype='int32'), }
    for user_id in range(len(session)):
        tclick = []
        click, pos, neg = session[user_id]
        for i in range(len(click)):
            tclick.append(news_index[click[i]])
        click = tclick

        if len(click) > MAX_CLICK:
            click = click[-MAX_CLICK:]
        else:
            click = [0] * (MAX_CLICK - len(click)) + click

        user['click'][user_id] = np.array(click)
    return user


# 构建候选新闻序列sess_all
def get_train_input(news_index, session):
    sess_pos = []
    sess_neg = []
    user_id = []
    for sess_id in range(len(session)):
        sess = session[sess_id]
        _, poss, negs = sess
        for i in range(len(poss)):
            pos = poss[i]
            neg = newsample(negs, npratio)
            sess_pos.append(pos)
            sess_neg.append(neg)
            user_id.append(sess_id)

    sess_all = np.zeros((len(sess_pos), 1 + npratio), dtype='int32')
    label = np.zeros((len(sess_pos), 1 + npratio))
    for sess_id in range(sess_all.shape[0]):
        pos = sess_pos[sess_id]
        negs = sess_neg[sess_id]
        # sess_all[sess_id,0] = news_index[pos]
        # index = 1
        # for neg in negs:
        #     sess_all[sess_id,index] = news_index[neg]
        #     index+=1
        # label[sess_id,0]=1
        # 细粒度keyerror（确保pos和neg所指位置有效）
        try:
            sess_all[sess_id, 0] = news_index[pos]
        except KeyError:
            # print(f"Warning: pos {pos} not found in news_index.")
            sess_all[sess_id, 0] = -1  # 或其他合适的默认值
        index = 1
        for neg in negs:
            try:
                sess_all[sess_id, index] = news_index[neg]
            except KeyError:
                # print(f"Warning: neg {neg} not found in news_index.")
                sess_all[sess_id, index] = -1  # 或其他合适的默认值
            index += 1
        label[sess_id, 0] = 1
    user_id = np.array(user_id, dtype='int32')

    return sess_all, user_id, label


def get_test_input(news_index, session):
    DocIds = []
    UserIds = []
    Labels = []
    Bound = []
    count = 0
    for sess_id in range(len(session)):
        _, poss, negs = session[sess_id]
        imp = {'labels': [],
               'docs': []}
        start = count
        for i in range(len(poss)):
            try:
                docid = news_index[poss[i]]
                DocIds.append(docid)
                Labels.append(1)
                UserIds.append(sess_id)
                count += 1
            except KeyError:
                print(f"Warning: pos {poss[i]} not found in news_index.")
        for i in range(len(negs)):
            try:
                docid = news_index[negs[i]]
                DocIds.append(docid)
                Labels.append(0)
                UserIds.append(sess_id)
                count += 1
            except KeyError:
                print(f"Warning: neg not found in news_index.")
        Bound.append([start, count])

    DocIds = np.array(DocIds, dtype='int32')
    UserIds = np.array(UserIds, dtype='int32')
    Labels = np.array(Labels, dtype='float32')

    return DocIds, UserIds, Labels, Bound

