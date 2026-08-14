# import os
#
# file_path = '/data/lc/MINDsmall_dev/behaviors.tsv'
# with open(file_path, 'r', encoding='utf-8') as f:
#     for line in f:
#         parts = line.strip().split('\t')
#         if len(parts) >= 4:
#             uid, time, history, impr = parts[:4]
#             print(f"用户ID: {uid}, 时间: {time}, 历史新闻: {history}, 候选新闻: {impr}")

import pickle
import pandas as pd

# 读取 pkl 文件
with open('/data/llc/adressaData/all_time_windows.pkl', 'rb') as f:
    data = pickle.load(f)
print(data)
#
# # 假设 data 是一个 DataFrame 或可以转成 DataFrame
# df = pd.DataFrame(data)
#
# # 保存为 CSV
# df.to_csv('all_time_windows.csv', index=False)
