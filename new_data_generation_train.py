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
        if os.path.exists(os.path.join(self.config['popularity_path'], 'news_publish_time.npy')):
            self.news_publish_time = np.load(os.path.join(self.config['popularity_path'], 'news_publish_time.npy'))
        else:
            self.load_news_publish_time()

    def load_news_publish_time(self):
        config = self.config
        path = config['data_root_path']
        news_id = np.ones(len(self.news_index) + 1) * np.inf
        with open(path + '/behaviors.tsv', "r") as rd:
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
        np.save(os.path.join(config['popularity_path'], 'news_publish_time.npy'), self.news_publish_time)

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
        np.save(os.path.join(config['popularity_path'], 'news_stat_imp.npy'), self.news_stat_imp)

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
        np.save(os.path.join(config['popularity_path'], 'news_stat_click.npy'), self.news_stat_click)

    def calculate_ctr(self, start_time):
        """计算各个新闻在每个时间桶的点击率"""
        config = self.config
        day = config['day']
        path = config['data_root_path']
        n = math.ceil(3600 * 24 / day)  # 时间桶数量

        # 初始化点击量矩阵 [新闻数量, 时间桶数量]
        news_ctr = np.zeros((len(self.news_index) + 1, n + 1))
        # 加载或计算新闻曝光量
        if os.path.exists(os.path.join(self.config['popularity_path'], 'news_stat_imp.npy')):
            self.news_stat_imp = np.load(os.path.join(self.config['popularity_path'], 'news_stat_imp.npy'))
        else:
            self.load_news_exposure(start_time)
        # 加载或计算新闻点击量
        if os.path.exists(os.path.join(self.config['popularity_path'], 'news_stat_click.npy')):
            self.news_stat_click = np.load(os.path.join(self.config['popularity_path'], 'news_stat_click.npy'))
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
        np.save(os.path.join(config['popularity_path'], 'news_stat_ctr.npy'), self.news_stat_ctr)

    def load_news_ctr(self, news_id, time_bucket, start_time):
        if os.path.exists(os.path.join(self.config['popularity_path'], 'news_stat_ctr.npy')):
            self.news_stat_ctr = np.load(os.path.join(self.config['popularity_path'], 'news_stat_ctr.npy'))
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
            is_train=True,
        )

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