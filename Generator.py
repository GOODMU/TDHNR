from torch.utils.data import Dataset, DataLoader
import torch
import numpy as np

# class get_hir_train_generator(Dataset):
#     def __init__(self, news_scoring, clicked_news, user_id, news_id, label):
#         self.news_emb = news_scoring
#         self.clicked_news = clicked_news
#         self.user_id = user_id
#         self.doc_id = news_id
#         self.label = label
#         self.ImpNum = self.label.shape[0]
#
#     def __len__(self):
#         return self.ImpNum
#
#     def __getitem__(self, idx):
#         print(f"idx={idx}")
#         start = idx
#         ed = (idx + 1
#         if ed > self.ImpNum:
#             ed = self.ImpNum
#         label = self.label[start:ed]
#         print(f"label_shape={label.shape}")
#         print(f"label={label}")
#
#         # 获得候选新闻序列
#         doc_ids = self.doc_id[start:ed]
#         print(f"doc_ids={doc_ids}")
#         title = self.__get_news(doc_ids)
#         print(f"title_shape={title.shape}")
#
#         # 获得用户点击新闻序列
#         user_ids = self.user_id[start:ed]
#         print(f"user_ids={user_ids}")
#         clicked_ids = self.clicked_news[user_ids]
#         print(f"clicked_ids={clicked_ids}")
#         user_title = self.__get_news(clicked_ids)
#         print(f"user_title_shape={user_title.shape}")
#
#         return ([torch.tensor(title), torch.tensor(user_title)], torch.tensor(label))
#
#     def __get_news(self, docids):
#         news_emb = self.news_emb[docids]
#         return news_emb

class get_hir_train_generator(Dataset):
    def __init__(self, news_scoring, clicked_news, user_id, news_id, label):
        self.news_emb = news_scoring
        self.clicked_news = clicked_news
        self.user_id = user_id
        self.doc_id = news_id
        self.label = label
        self.ImpNum = self.label.shape[0]

    def __len__(self):
        return self.ImpNum

    def __getitem__(self, idx):
        label = self.label[idx:idx+1]
        label=label.squeeze()

        # 获得候选新闻序列
        doc_ids = self.doc_id[idx:idx+1]
        try:
            title = self.__get_news(doc_ids)
        except IndexError:
            print(f"IndexError occurred for doc_ids: {doc_ids}")
            # 可以根据具体情况进行处理，例如返回默认值
            title = np.zeros((self.news_emb.shape[1],))
        title=title.squeeze()

        # 获得用户点击新闻序列
        user_ids = self.user_id[idx:idx+1]
        clicked_ids = self.clicked_news[user_ids]
        try:
            user_title = self.__get_news(clicked_ids)
        except IndexError:
            print(f"IndexError occurred for clicked_ids: {clicked_ids}")
            user_title = np.zeros((self.news_emb.shape[1],))
        user_title=user_title.squeeze()

        return ([torch.tensor(title), torch.tensor(user_title)], torch.tensor(label))

    def __get_news(self, docids):
        news_emb = self.news_emb[docids]
        return news_emb

class get_test_generator(Dataset):
    def __init__(self, news_scoring, docids, userids, clicked_news):
        self.docids = docids
        self.userids = userids
        self.news_scoring = news_scoring
        self.clicked_news = clicked_news
        self.ImpNum = self.docids.shape[0]

    def __len__(self):
        return self.ImpNum

    def __getitem__(self, idx):
        docids = self.docids[idx:idx+1]
        userisd = self.userids[idx:idx+1]
        clicked_ids = self.clicked_news[userisd]

        title = self.__get_news(docids)
        user_title = self.__get_news(clicked_ids)
        user_title=user_title.squeeze()

        return [torch.tensor(title), torch.tensor(user_title)]

    def __get_news(self, docids):
        news_scoring = self.news_scoring[docids]
        return news_scoring