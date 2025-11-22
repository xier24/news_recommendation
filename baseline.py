# 1. 导包
import time
import math
import os
from tqdm import tqdm
import gc
import pickle
import random
from datetime import datetime
from operator import itemgetter
import numpy as np
import pandas as pd
import warnings
# from collections import defaultdict, collections
# 修复后：仅导入需要的 defaultdict
from collections import defaultdict
import collections
warnings.filterwarnings('ignore')

# 2. 路径配置（根据实际环境调整，此处为天池平台示例路径）
# data_path = '/root/autodl-tmp/tianchi/data'  # 数据存储路径
# save_path = '/root/autodl-tmp/tianchi/temp_results/'  # 结果保存路径
# 若本地运行，可替换为：
data_path = './data/'
save_path = './temp_results/'
# 确保保存路径存在，不存在则创建
if not os.path.exists(save_path):
    os.makedirs(save_path)

# 3. DataFrame节省内存函数
def reduce_mem(df):
    """
    优化DataFrame内存占用：根据数据范围调整数值类型（int/float）
    :param df: 待优化的DataFrame
    :return: 优化后的DataFrame
    """
    starttime = time.time()
    numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
    start_mem = df.memory_usage().sum() / 1024**2  # 初始内存（MB）
    for col in df.columns:
        col_type = df[col].dtypes
        if col_type in numerics:
            c_min = df[col].min()
            c_max = df[col].max()
            if pd.isnull(c_min) or pd.isnull(c_max):
                continue
            # 调整整数类型（int8/int16/int32/int64）
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
            # 调整浮点数类型（float16/float32/float64）
            else:
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
    end_mem = df.memory_usage().sum() / 1024**2  # 优化后内存（MB）
    print(f'-- Mem. usage decreased to {end_mem:5.2f} Mb ({100*(start_mem-end_mem)/start_mem:.1f}% reduction), time spend:{(time.time()-starttime)/60:2.2f} min')
    return df

# 4. 数据读取函数（全量/采样数据）
def get_all_click_sample(data_path, sample_nums=10000):
    """
    从训练集中采样部分用户数据（用于调试代码，减少内存占用）
    :param data_path: 数据路径
    :param sample_nums: 采样用户数量
    :return: 采样后的点击数据DataFrame
    """
    all_click = pd.read_csv(os.path.join(data_path, 'train_click_log.csv'))
    all_user_ids = all_click['user_id'].unique()
    # 随机采样用户
    sample_user_ids = np.random.choice(all_user_ids, size=sample_nums, replace=False)
    all_click = all_click[all_click['user_id'].isin(sample_user_ids)]
    # 去重（同一用户对同一文章的同一时间点击）
    all_click = all_click.drop_duplicates(['user_id', 'click_article_id', 'click_timestamp'])
    return all_click

def get_all_click_df(data_path, offline=True):
    """
    读取全量点击数据（支持线下验证/线上提交两种模式）
    :param data_path: 数据路径
    :param offline: True=仅用训练集（线下验证），False=训练集+测试集A（线上提交）
    :return: 全量去重后的点击数据DataFrame
    """
    if offline:
        all_click = pd.read_csv(os.path.join(data_path, 'train_click_log.csv'))
    else:
        # 线上模式：合并训练集和测试集A的点击数据
        trn_click = pd.read_csv(os.path.join(data_path, 'train_click_log.csv'))
        tst_click = pd.read_csv(os.path.join(data_path, 'testA_click_log.csv'))
        all_click = pd.concat([trn_click, tst_click], ignore_index=True)  # 替换append（pandas新版本推荐concat）
    # 去重（同一用户对同一文章的同一时间点击）
    all_click = all_click.drop_duplicates(['user_id', 'click_article_id', 'click_timestamp'])
    # 调用内存优化函数
    all_click = reduce_mem(all_click)
    return all_click

# 5. 用户-文章-点击时间相关工具函数
def get_user_item_time(click_df):
    """
    构建用户-文章-点击时间字典：{user_id: [(article_id1, timestamp1), (article_id2, timestamp2), ...]}
    :param click_df: 点击数据DataFrame
    :return: 用户-文章-时间字典
    """
    # 按点击时间排序（确保序列时序性）
    click_df_sorted = click_df.sort_values('click_timestamp', ignore_index=True)
    
    def make_item_time_pair(df):
        """辅助函数：将单用户的文章和时间打包为元组列表"""
        return list(zip(df['click_article_id'], df['click_timestamp']))
    
    # 按用户分组，生成每个用户的文章-时间序列
    user_item_time_df = click_df_sorted.groupby('user_id')[['click_article_id', 'click_timestamp']].apply(
        make_item_time_pair
    ).reset_index().rename(columns={0: 'item_time_list'})
    # 转换为字典（便于后续查询）
    user_item_time_dict = dict(zip(user_item_time_df['user_id'], user_item_time_df['item_time_list']))
    return user_item_time_dict

def get_item_topk_click(click_df, k):
    """
    获取点击量Top-K的文章（用于召回时补全冷启动用户）
    :param click_df: 点击数据DataFrame
    :param k: Top-K的数量
    :return: Top-K文章的ID列表
    """
    topk_click = click_df['click_article_id'].value_counts().index[:k].tolist()
    return topk_click

# 6. ItemCF物品相似度计算
def itemcf_sim(df):
    """
    计算ItemCF物品相似度矩阵（考虑用户点击序列长度的惩罚）
    :param df: 全量点击数据DataFrame
    :return: 物品相似度字典（i2i_sim_[i][j] = 物品i与j的相似度）
    """
    # 1. 获取用户-文章-时间字典
    user_item_time_dict = get_user_item_time(df)
    
    # 2. 初始化物品相似度字典和物品点击次数字典
    i2i_sim = {}  # 临时相似度（未归一化）
    item_cnt = defaultdict(int)  # 物品被点击的总次数（用于归一化）
    
    # 3. 遍历每个用户的点击序列，计算物品共现次数
    for user, item_time_list in tqdm(user_item_time_dict.items(), desc="Calculating item co-occurrence"):
        user_click_items = len(item_time_list)  # 当前用户的点击文章数
        for i, i_click_time in item_time_list:
            # 累计物品i的点击次数
            item_cnt[i] += 1
            # 初始化物品i的相似度字典（若不存在）
            i2i_sim.setdefault(i, {})
            # 遍历当前用户的其他点击物品j
            for j, j_click_time in item_time_list:
                if i == j:  # 排除物品与自身的相似度
                    continue
                # 初始化物品j在i相似度字典中的键（若不存在）
                i2i_sim[i].setdefault(j, 0)
                # 相似度累加：加入用户点击序列长度的惩罚（避免活跃用户过度影响）
                i2i_sim[i][j] += 1 / math.log(user_click_items + 1)  # log(点击数+1)避免分母为0
    
    # 4. 相似度归一化（使用余弦相似度公式）
    i2i_sim_ = i2i_sim.copy()
    for i, related_items in i2i_sim.items():
        for j, wij in related_items.items():
            # 余弦归一化：wij / sqrt(点击数i * 点击数j)
            i2i_sim_[i][j] = wij / math.sqrt(item_cnt[i] * item_cnt[j])
    
    # 5. 保存相似度矩阵到本地（避免重复计算）
    with open(os.path.join(save_path, 'itemcf_i2i_sim.pkl'), 'wb') as f:
        pickle.dump(i2i_sim_, f)
    print(f"ItemCF similarity matrix saved to {os.path.join(save_path, 'itemcf_i2i_sim.pkl')}")
    
    return i2i_sim_

# 7. ItemCF文章推荐函数
def item_based_recommend(user_id, user_item_time_dict, i2i_sim, sim_item_topk, recall_item_num, item_topk_click):
    """
    基于ItemCF的召回：为单个用户推荐文章
    :param user_id: 目标用户ID
    :param user_item_time_dict: 用户-文章-时间字典
    :param i2i_sim: 物品相似度字典
    :param sim_item_topk: 为每个历史物品取Top-K相似物品
    :param recall_item_num: 最终召回的物品总数
    :param item_topk_click: 点击量Top-K文章（补全用）
    :return: 召回的文章列表（含分数）：[(article_id1, score1), (article_id2, score2), ...]
    """
    # 1. 获取用户历史点击的文章（去重）
    user_hist_items = user_item_time_dict[user_id]  # 历史点击序列：[(item1, time1), ...]
    user_hist_items_set = {item for item, _ in user_hist_items}  # 历史物品集合（用于排除重复推荐）
    
    # 2. 基于历史物品计算推荐分数
    item_rank = defaultdict(int)  # 推荐物品分数字典
    for loc, (hist_item, hist_time) in enumerate(user_hist_items):
        # 遍历当前历史物品的Top-K相似物品
        # 若历史物品无相似物品（冷启动），跳过
        if hist_item not in i2i_sim:
            continue
        # 按相似度降序取Top-K相似物品
        sim_items = sorted(i2i_sim[hist_item].items(), key=lambda x: x[1], reverse=True)[:sim_item_topk]
        for sim_item, sim_score in sim_items:
            # 排除用户已点击过的物品
            if sim_item in user_hist_items_set:
                continue
            # 累加相似度分数（历史物品越新，权重可调整，此处暂等权）
            item_rank[sim_item] += sim_score
    
    # 3. 若召回数量不足，用热门文章补全（处理冷启动用户）
    if len(item_rank) < recall_item_num:
        # 遍历热门文章，填充未召回的位置
        for hot_item in item_topk_click:
            if hot_item not in user_hist_items_set and hot_item not in item_rank:
                # 给热门文章赋负分（确保排在相似推荐之后）
                item_rank[hot_item] = -len(item_rank) - 100
                if len(item_rank) == recall_item_num:
                    break
    
    # 4. 按分数降序排序，取前recall_item_num个物品
    item_rank_sorted = sorted(item_rank.items(), key=lambda x: x[1], reverse=True)[:recall_item_num]
    return item_rank_sorted

# 8. 全量用户召回与结果转换
def generate_user_recall_dict(all_click_df, i2i_sim, sim_item_topk=10, recall_item_num=10):
    """
    为所有用户生成召回结果（字典形式）
    :param all_click_df: 全量点击数据DataFrame
    :param i2i_sim: 物品相似度字典
    :param sim_item_topk: 每个历史物品取Top-K相似物品
    :param recall_item_num: 每个用户召回物品总数
    :return: 用户召回字典：{user_id: [(article_id1, score1), ...]}
    """
    # 1. 准备依赖数据
    user_item_time_dict = get_user_item_time(all_click_df)  # 用户-文章-时间字典
    item_topk_click = get_item_topk_click(all_click_df, k=50)  # Top50热门文章（补全用）
    
    # 2. 为每个用户生成召回结果
    user_recall_items_dict = collections.defaultdict(list)
    all_users = all_click_df['user_id'].unique()  # 所有用户ID
    for user in tqdm(all_users, desc="Generating recall for all users"):
        user_recall = item_based_recommend(
            user_id=user,
            user_item_time_dict=user_item_time_dict,
            i2i_sim=i2i_sim,
            sim_item_topk=sim_item_topk,
            recall_item_num=recall_item_num,
            item_topk_click=item_topk_click
        )
        user_recall_items_dict[user] = user_recall
    
    return user_recall_items_dict

def recall_dict_to_df(user_recall_items_dict):
    """
    将用户召回字典转换为DataFrame（便于后续排序与提交）
    :param user_recall_items_dict: 用户召回字典
    :return: 召回结果DataFrame：columns = ['user_id', 'click_article_id', 'pred_score']
    """
    user_item_score_list = []
    for user, items in tqdm(user_recall_items_dict.items(), desc="Converting recall dict to DataFrame"):
        for item, score in items:
            user_item_score_list.append([user, item, score])
    # 转换为DataFrame并优化内存
    recall_df = pd.DataFrame(user_item_score_list, columns=['user_id', 'click_article_id', 'pred_score'])
    recall_df = reduce_mem(recall_df)
    return recall_df

# 9. 生成提交文件
def submit(recall_df, topk=5, model_name=None, save_path=save_path):
    """
    生成比赛提交文件（按用户ID分组，取Top5推荐文章）
    :param recall_df: 召回结果DataFrame（含user_id, click_article_id, pred_score）
    :param topk: 每个用户推荐的文章数量（比赛要求为5）
    :param model_name: 模型名称（用于文件名）
    :param save_path: 提交文件保存路径
    :return: 提交文件DataFrame
    """
    if recall_df['pred_score'].dtype == 'float16':
        recall_df['pred_score'] = recall_df['pred_score'].astype('float32')
    # 1. 按用户ID分组，按分数降序排序并分配排名
    recall_df_sorted = recall_df.sort_values(by=['user_id', 'pred_score'], ascending=[True, False], ignore_index=True)
    # 为每个用户的推荐结果分配排名（分数相同则按先出现顺序排）
    recall_df_sorted['rank'] = recall_df_sorted.groupby('user_id')['pred_score'].rank(ascending=False, method='first').astype(int)
    
    # 2. 验证每个用户至少有topk个推荐结果（避免提交格式错误）
    user_max_rank = recall_df_sorted.groupby('user_id')['rank'].max()
    assert user_max_rank.min() >= topk, f"部分用户推荐数量不足{topk}篇，请检查召回逻辑！"
    
    # 3. 筛选TopK结果并调整格式（宽表：user_id + article_1~article_5）
    submit_df = recall_df_sorted[recall_df_sorted['rank'] <= topk].copy()
    # 透视表：将rank列转换为列名（article_1~article_5）
    submit_df_pivot = submit_df.pivot_table(
        index='user_id',
        columns='rank',
        values='click_article_id',
        aggfunc='first'  # 确保每个(user_id, rank)唯一
    ).reset_index()
    # 重命名列（符合比赛提交格式）
    submit_df_pivot.columns = ['user_id'] + [f'article_{i}' for i in range(1, topk+1)]
    
    # 4. 保存提交文件
    if model_name is None:
        model_name = 'itemcf_baseline'
    current_date = datetime.today().strftime('%m-%d')
    save_file = os.path.join(save_path, f'{model_name}_{current_date}.csv')
    submit_df_pivot.to_csv(save_file, index=False, header=True, encoding='utf-8')
    print(f"Submit file saved to: {save_file}")
    
    return submit_df_pivot

# 10. 主执行流程（线下验证/线上提交二选一）
if __name__ == "__main__":
    # --------------------------
    # 选项1：线下验证（仅用训练集）
    # --------------------------
    # # 读取线下数据
    # all_click_df = get_all_click_df(data_path, offline=True)
    # # 计算物品相似度（线下）
    # i2i_sim = itemcf_sim(all_click_df)
    # # 生成线下召回结果
    # user_recall_dict = generate_user_recall_dict(
    #     all_click_df=all_click_df,
    #     i2i_sim=i2i_sim,
    #     sim_item_topk=10,
    #     recall_item_num=10
    # )
    # # 转换为DataFrame
    # recall_df = recall_dict_to_df(user_recall_dict)
    # # （线下验证需自行划分验证集，此处略）

    # --------------------------
    # 选项2：线上提交（训练集+测试集A）
    # --------------------------
    # 1. 读取线上全量数据（训练集+测试集A）
    print("Step 1: Loading full online data...")
    all_click_df = get_all_click_df(data_path, offline=False)
    
    # 2. 计算ItemCF物品相似度（若已计算可跳过，直接加载）
    print("Step 2: Calculating ItemCF similarity matrix...")
    # 若已保存相似度矩阵，可替换为：
    # i2i_sim = pickle.load(open(os.path.join(save_path, 'itemcf_i2i_sim.pkl'), 'rb'))
    i2i_sim = itemcf_sim(all_click_df)
    
    # 3. 为所有用户生成召回结果（每个用户召回10篇，后续选Top5）
    print("Step 3: Generating recall results for all users...")
    user_recall_dict = generate_user_recall_dict(
        all_click_df=all_click_df,
        i2i_sim=i2i_sim,
        sim_item_topk=10,  # 每个历史物品取Top10相似物品
        recall_item_num=10  # 每个用户召回10篇文章
    )
    
    # 4. 召回结果转换为DataFrame
    print("Step 4: Converting recall dict to DataFrame...")
    recall_df = recall_dict_to_df(user_recall_dict)
    
    # 5. 筛选测试集用户并生成提交文件
    print("Step 5: Generating submit file...")
    # 读取测试集A的用户（仅为测试集用户生成提交结果）
    tst_click = pd.read_csv(os.path.join(data_path, 'testA_click_log.csv'))
    tst_users = tst_click['user_id'].unique()
    # 筛选测试集用户的召回结果
    tst_recall_df = recall_df[recall_df['user_id'].isin(tst_users)].copy()
    # 生成提交文件（Top5推荐）
    submit_df = submit(recall_df=tst_recall_df, topk=5, model_name='itemcf_baseline')
    
    print("All steps completed!")