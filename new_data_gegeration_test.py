import os
import numpy as np
from datetime import datetime
import math
from Hypers import *
import random
from Utils import build_caum_time_windows

# 假设 parse_time_bucket 函数已经定义
def parse_time_bucket(time_str):
    return datetime.strptime(time_str, '%m/%d/%Y %I:%M:%S %p').timestamp()

class DataGeneration:
    def __init__(self, config,news_index):
        self.config = config
        self.news_index = news_index
        # 初始化新闻曝光量和点击量为 None
        self.news_stat_imp = None
        self.news_stat_click = None
        # 加载新闻发布时间（第一次出现时间）
        cache_name = self._cache_prefix() + '_publish_time.npy'
        cache_path = os.path.join(self.config['popularity_path'], cache_name)
        if os.path.exists(cache_path):
            self.news_publish_time = np.load(cache_path)
        else:
            self.load_news_publish_time()

    def _behaviors_path(self):
        behaviors_file = self.config.get('behaviors_file', 'behaviors.tsv')
        return os.path.join(self.config['data_root_path'], behaviors_file)

    def _cache_prefix(self):
        tag = os.path.basename(self.config['data_root_path'].rstrip('/'))
        behaviors_file = self.config.get('behaviors_file', 'behaviors.tsv')
        return f'news_{tag}_{behaviors_file.replace(".tsv", "")}'

    def load_news_publish_time(self):
        config = self.config
        news_id = np.ones(len(self.news_index) + 1) * np.inf
        with open(self._behaviors_path(), "r") as rd:
            for line in rd:
                uid, Time, history, impr = line.strip("\n").split('\t')[-4:]
                # 处理 impr 数据
                for i in impr.split():
                    key = i.split("-")[0]  # 提取新闻 ID 前缀
                    if key in self.news_index:
                        current_time = parse_time_bucket(Time)
                        index = self.news_index[key]
                        if current_time <= news_id[index]:
                            news_id[index] = current_time
                    else:
                        # 可选：打印警告信息或跳过不存在的键
                        # print(f"Warning: Key '{key}' not found in news_index.")
                        continue

                # 处理 history 数据
                for j in history.split():
                    if j in self.news_index:
                        current_time = parse_time_bucket(Time)
                        index = self.news_index[j]
                        if current_time <= news_id[index]:
                            news_id[index] = current_time
                    else:
                        # 可选：打印警告信息或跳过不存在的键
                        # print(f"Warning: News ID '{j}' not found in news_index.")
                        continue
        news_id[0] = 0
        self.news_publish_time = news_id
        np.save(os.path.join(config['popularity_path'], self._cache_prefix() + '_publish_time.npy'), self.news_publish_time)

    # 根据新闻被点击的时间计算新闻在某时间段内的曝光量
    def load_news_exposure(self,start_time):
        """计算每个新闻在各个时间桶中的曝光量"""
        config = self.config
        day = config['day']
        path = config['data_root_path']
        n = math.ceil(3600*24/ day)  # 时间桶数量

        # 初始化曝光量矩阵 [新闻数量, 时间桶数量]
        news_exposure = np.zeros((len(self.news_index) + 1, n + 1))

        with open(path + '/behaviors.tsv', "r") as re:
            for line in re:
                uid, Time, history, impr = line.strip("\n").split('\t')[-4:]
                time_bucket = math.ceil((parse_time_bucket(Time)-start_time)/ day)

                # 处理展示列表中的每条新闻
                for item in impr.split():
                    news_id = item.split("-")[0]
                    if news_id in self.news_index:
                        news_idx = self.news_index[news_id]
                        if time_bucket <= n:  # 确保时间桶索引在范围内
                            news_exposure[news_idx, time_bucket] += 1

        self.news_stat_imp = news_exposure
        np.save(os.path.join(config['popularity_path'], 'news_stat_imp1.npy'), self.news_stat_imp)

    def load_news_clicks(self,start_time):
        """计算每个新闻在各个时间桶中的点击量"""
        config = self.config
        day = config['day']
        path = config['data_root_path']
        n = math.ceil(3600*24/ day)  # 时间桶数量

        # 初始化点击量矩阵 [新闻数量, 时间桶数量]
        news_clicks = np.zeros((len(self.news_index) + 1, n + 1))

        with open(path + '/behaviors.tsv', "r") as re:
            for line in re:
                uid, Time, history, impr = line.strip("\n").split('\t')[-4:]
                delta_time = parse_time_bucket(Time) - start_time
                if delta_time < 0:
                    print(f"Warning: 时间早于起始时间：{Time}")
                    time_bucket = 0
                else:
                    time_bucket = math.ceil(delta_time / day)

                # 处理展示列表中的每条新闻，统计点击
                for item in impr.split():
                    news_id, click_label = item.split("-")
                    if news_id in self.news_index and int(click_label) == 1:
                        news_idx = self.news_index[news_id]
                        if time_bucket <= n:  # 确保时间桶索引在范围内
                            news_clicks[news_idx, time_bucket] += 1

        self.news_stat_click = news_clicks
        np.save(os.path.join(config['popularity_path'], 'news_stat_click1.npy'), self.news_stat_click)

    def calculate_ctr(self, start_time):
        """计算各个新闻在每个时间桶的点击率"""
        config = self.config
        day = config['day']
        path = config['data_root_path']
        n = math.ceil(3600 * 24 / day)  # 时间桶数量

        # 初始化点击量矩阵 [新闻数量, 时间桶数量]
        news_ctr = np.zeros((len(self.news_index) + 1, n + 1))
        # 加载或计算新闻曝光量
        if os.path.exists(os.path.join(self.config['popularity_path'], 'news_stat_imp1.npy')):
            self.news_stat_imp = np.load(os.path.join(self.config['popularity_path'], 'news_stat_imp1.npy'))
        else:
            self.load_news_exposure(start_time)
        # 加载或计算新闻点击量
        if os.path.exists(os.path.join(self.config['popularity_path'], 'news_stat_click1.npy')):
            self.news_stat_click = np.load(os.path.join(self.config['popularity_path'], 'news_stat_click1.npy'))
        else:
            self.load_news_clicks(start_time)

        with open(path + '/behaviors.tsv', "r") as re:
            for line in re:
                uid, Time, history, impr = line.strip("\n").split('\t')[-4:]
                delta_time = parse_time_bucket(Time) - start_time
                if delta_time < 0:
                    print(f"Warning: 时间早于起始时间：{Time}")
                    time_bucket = 0
                else:
                    time_bucket = math.ceil(delta_time / day)

                # 处理展示列表中的每条新闻，统计点击
                for item in impr.split():
                    news_id, click_label = item.split("-")
                    if news_id in self.news_index and int(click_label) == 1:
                        news_idx = self.news_index[news_id]
                        exposure = self.news_stat_imp[news_idx, time_bucket]
                        clicks = self.news_stat_click[news_idx, time_bucket]
                        if time_bucket <= n and exposure!=0:  # 确保时间桶索引在范围内
                            news_ctr[news_idx, time_bucket] = clicks / exposure
                        else: news_ctr[news_idx, time_bucket] =0
        self.news_stat_ctr = news_ctr
        np.save(os.path.join(config['popularity_path'], 'news_stat_ctr1.npy'), self.news_stat_ctr)

    def load_news_ctr(self, news_id, time_bucket, start_time):
        if os.path.exists(os.path.join(self.config['popularity_path'], 'news_stat_ctr1.npy')):
            self.news_stat_ctr = np.load(os.path.join(self.config['popularity_path'], 'news_stat_ctr1.npy'))
        else:
            self.calculate_ctr(start_time)
            print("已加载新闻点击量")
        if news_id in self.news_index:
            ctr=self.news_stat_ctr[self.news_index[news_id], time_bucket]
        else:
            ctr = 0.0
        return ctr

class UserContent:
    def __init__(self, dg,news_vert,news_subvert):
        self.dg = dg
        self.news2topic = news_vert
        self.news2subtopic = news_subvert

    def load_user_data_by_time_window(self, time_window_size, slide_step):
        behaviors_file = self.dg.config.get('behaviors_file', 'behaviors.tsv')
        return build_caum_time_windows(
            self.dg.config['data_root_path'],
            behaviors_file,
            self.news2topic,
            self.news2subtopic,
            time_window_size,
            slide_step,
            is_train=False,
        )

# 读冷启动用户
    # def load_user_data_by_time_window(self, time_window_size, slide_step):
    #     path = self.dg.config['data_root_path']
    #     all_time_windows = []
    #
    #     # 加载新闻id到类别和子类别映射的数据
    #     news2topic = self.news2topic
    #     news2subtopic = self.news2subtopic
    #
    #     # 收集所有点击历史为空的用户的候选新闻记录
    #     candidate_records = []  # 存储 (uid, time, impr)
    #     all_times = []  # 用于确定全局时间范围（仅为了填充时间窗口字段）
    #     with open(path + '/behaviors0.tsv', "r") as rd:
    #         for line in rd:
    #             uid, Time, history, impr = line.strip("\n").split('\t')[-4:]
    #
    #             # 仅保留点击历史为空的用户
    #             if not history.strip():
    #                 current_time = parse_time_bucket(Time)
    #                 candidate_records.append((uid, current_time, impr))
    #                 all_times.append(current_time)
    #
    #     # 若无符合条件的用户，返回空列表
    #     if not candidate_records:
    #         print("警告：无点击历史为空的用户数据")
    #         return all_time_windows
    #
    #     # 确定全局时间范围（仅用于填充时间窗口的start和end，无实际过滤作用）
    #     min_time = min(all_times)
    #     max_time = max(all_times)
    #     # 构造一个覆盖所有用户的"虚拟"时间窗口
    #     global_start = min_time
    #     global_end = max_time
    #
    #     # 所有用户均视为活跃用户（点击历史为空且有候选新闻）
    #     active_users = set(uid for (uid, _, _) in candidate_records)
    #
    #     # 初始化点击相关字段（全部为空，因无点击历史）
    #     user_click_news = {uid: [] for uid in active_users}
    #     user_click_news_topics = {uid: [] for uid in active_users}
    #     user_click_news_subtopics = {uid: [] for uid in active_users}
    #     user_click_news_ctr = {uid: {} for uid in active_users}
    #
    #     # 处理所有候选新闻（不进行时间窗口过滤）
    #     user_candidate_news = {}
    #     user_candidate_news_labels = {}
    #     user_candidate_news_topics = {}
    #     user_candidate_news_subtopics = {}
    #     user_candidate_news_ctr = {}
    #
    #     # 时间桶计算（基于全局时间范围）
    #     time_bucket = math.ceil((global_start - min_time) / self.dg.config['day'])
    #
    #     for uid, time, impr in candidate_records:
    #         impr_news = impr.split()
    #         ctr_list = []
    #
    #         for item in impr_news:
    #             news_id, click_label = item.split("-")
    #             click_label = int(click_label)
    #             ctr = self.dg.load_news_ctr(news_id, time_bucket, global_start)
    #             ctr_list.append((news_id, ctr, click_label))
    #
    #         # 分离正例和负例
    #         positive = [(nid, ctr) for nid, ctr, label in ctr_list if label == 1]
    #         negative = [(nid, ctr) for nid, ctr, label in ctr_list if label == 0]
    #         # 排序正例并取 Top 3
    #         top_positive = sorted(positive, key=lambda x: x[1], reverse=True)[:3]
    #         # 排序负例并取前3*npratio个
    #         sampled_size = min(3 * npratio, len(negative))
    #         sampled_negative = sorted(negative, key=lambda x: x[1], reverse=True)[:sampled_size]
    #         selected_pos = [x[0] for x in top_positive]
    #         selected_neg = [x[0] for x in sampled_negative]
    #         # 更新用户数据
    #         candidate_news = selected_pos + selected_neg
    #         labels = [1] * len(selected_pos) + [0] * len(selected_neg)
    #         # 打包打乱顺序避免偏差
    #         combined = list(zip(candidate_news, labels))
    #         random.shuffle(combined)
    #         # 解包回原来的结构
    #         candidate_news[:], labels[:] = zip(*combined)
    #         # 查找候选新闻对应的类别和子类别
    #         # 收集候选新闻的类别和子类别
    #         candidate_topics = [news2topic.get(news_id, 0) for news_id in candidate_news]
    #         candidate_subtopics = [news2subtopic.get(news_id, 0) for news_id in candidate_news]
    #
    #         user_candidate_news[uid] = candidate_news
    #         user_candidate_news_labels[uid] = labels
    #         user_candidate_news_topics[uid] = candidate_topics
    #         user_candidate_news_subtopics[uid] = candidate_subtopics
    #
    #         user_candidate_news_ctr[uid] = {nid: ctr for nid, ctr in(top_positive + sampled_negative)}
    #     # 构造单个时间窗口信息（包含所有用户）
    #     time_window_info = {
    #         'start_time': global_start,
    #         'end_time': global_end,
    #         'active_users': active_users,
    #         'user_click_news': user_click_news,
    #         'user_candidate_news': user_candidate_news,
    #         'target': user_candidate_news_labels,
    #         'user_click_news_topics': user_click_news_topics,
    #         'user_click_news_subtopics': user_click_news_subtopics,
    #         'user_candidate_news_topics': user_candidate_news_topics,
    #         'user_candidate_news_subtopics': user_candidate_news_subtopics,
    #         'user_click_news_ctr': user_click_news_ctr,
    #         'user_candidate_news_ctr': user_candidate_news_ctr,
    #     }
    #     all_time_windows.append(time_window_info)
    #
    #     return all_time_windows


    def save_time_windows(self, time_windows, path):
        """保存时间窗口数据到本地"""
        import pickle
        with open(path, 'wb') as f:
            pickle.dump(time_windows, f)
        print(f"时间窗口数据已保存到 {path}")

    def load_saved_time_windows(self, path):
        """从本地加载时间窗口数据"""
        import pickle
        if not os.path.exists(path):
            raise FileNotFoundError(f"数据文件不存在: {path}")

        with open(path, 'rb') as f:
            return pickle.load(f)
