"""生成 CAUM 风格采样（无 CTR 筛选）的训练/测试时间窗 pkl 文件。"""
import os
import nltk

from Hypers import *
from Preprocessing import read_news, get_doc_input
import new_data_generation_train as tr
import new_data_gegeration_test as ts

try:
    nltk.data.find('/data/llc/home/lic/nltk_data/tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

data_root_path = '/data/lc'
data_root_path_popularity = '/data/llc'
data_root_path_train = '/data/lc/MINDsmall_train'
data_root_path_test = '/data/lc/MINDsmall_dev'

train_time_window_size = 3600 * 24
train_slide_step = 3600 * 12
test_time_window_size = 3600 * 23
test_slide_step = 3600 * 24

news, news_index, category_dict, subcategory_dict, word_dict, content_dict, entity_dict, n_topic, n_subtopic = read_news(data_root_path)
_, news_vert, news_subvert = get_doc_input(news, news_index, category_dict, subcategory_dict, word_dict, content_dict, entity_dict)

config_train = {
    'day': 3600 * 24 * 2,
    'data_root_path': data_root_path_train,
    'popularity_path': data_root_path_popularity,
    'behaviors_file': 'behaviors.tsv',
}
dg_train = tr.DataGeneration(config_train, news_index)
uc_train = tr.UserContent(dg_train, news_vert, news_subvert)
print('生成训练时间窗 (CAUM 采样)...')
all_time_windows = uc_train.load_user_data_by_time_window(train_time_window_size, train_slide_step)
uc_train.save_time_windows(all_time_windows, 'all_time_windows_caum.pkl')
print(f'训练窗数: {len(all_time_windows)}')
if all_time_windows:
    w = all_time_windows[0]
    print(f'首个训练窗: 用户数={len(w["active_users"])}, behavior记录数={len(w.get("window_records", []))}')

config_test = {
    'day': 3600 * 24,
    'data_root_path': data_root_path_test,
    'popularity_path': data_root_path_popularity,
    'behaviors_file': 'behaviors.tsv',
}
dg_test = ts.DataGeneration(config_test, news_index)
uc_test = ts.UserContent(dg_test, news_vert, news_subvert)
print('生成测试时间窗 (CAUM 全量 impression)...')
val_time_windows = uc_test.load_user_data_by_time_window(test_time_window_size, test_slide_step)
uc_test.save_time_windows(val_time_windows, 'val_time_windows_caum.pkl')
print(f'测试窗数: {len(val_time_windows)}')
if val_time_windows:
    w = val_time_windows[0]
    users = list(w['active_users'])
    lens = [len(w['user_candidate_news'][u]) for u in users[:1000]]
    pos = [sum(w['target'][u]) for u in users[:1000]]
    print(f'首个测试窗用户数: {len(users)}')
    print(f'候选数(前1000用户): mean={sum(lens)/len(lens):.1f}, min={min(lens)}, max={max(lens)}')
    print(f'正例数(前1000用户): mean={sum(pos)/len(pos):.2f}')

print('完成: all_time_windows_caum.pkl, val_time_windows_caum.pkl')
