import torch
import numpy as np
import random
from sklearn.model_selection import train_test_split

def set_all_seeds(seed):
    """强制固定所有随机种子，保证实验绝对可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def prepare_data_splits(X, T, Y_obs, Y0_clean, true_CATE, seed, device='cuda'):
    """
    将全量数据划分为: Train (60%), Val (20%), Test (20%)
    """
    indices = np.arange(len(X))
    
    # 第一次切分：分出 Test (12.5%)
    train_val_idx, test_idx = train_test_split(indices, test_size=0.125, random_state=seed)
    # 第二次切分：从剩余的 80% 中分出 Val (占总体的 12.5%)
    train_idx, val_idx = train_test_split(train_val_idx, test_size=0.125, random_state=seed) 

    def to_dict(idx):
        return {
            'X': X[idx].to(device),
            'T': T[idx].to(device),
            'Y_obs': Y_obs[idx].to(device),
            'Y0_clean': Y0_clean[idx].to(device),
            'true_CATE': true_CATE[idx].to(device)
        }

    return to_dict(train_idx), to_dict(val_idx), to_dict(test_idx)

def get_subset(X, T, Y_obs, Y0_clean, true_CATE, indices, device):
    """根据索引切分数据并推送到计算设备"""
    return {
        'X': X[indices].to(device),
        'T': T[indices].to(device),
        'Y_obs': Y_obs[indices].to(device),
        'Y0_clean': Y0_clean[indices].to(device),
        'true_CATE': true_CATE[indices].to(device)
    }

def calculate_fpr_fnr(selected_indices, true_indices, total_features=500):
    """
    计算假正率(FPR - 多选) 和 假负率(FNR - 少选)
    """
    selected_set = set(selected_indices)
    true_set = set(true_indices)
    
    tp = len(selected_set.intersection(true_set))
    fp = len(selected_set - true_set) # 多选了几个(噪声)
    fn = len(true_set - selected_set) # 少选了几个(真命天子)
    tn = total_features - len(true_set) - fp
    
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    
    return fpr, fnr, fp, fn

def calculate_local_fpr_fnr(selected_G, selected_B, true_cate_indices):
    """
    计算基于 Stage 1 过滤池 (B) 的局部 FPR 和全局 FNR
    """
    selected_G_set = set(selected_G)
    selected_B_set = set(selected_B)
    true_cate_set = set(true_cate_indices)
    
    fp = len(selected_G_set - true_cate_set) # G 多选的噪声
    fn = len(true_cate_set - selected_G_set) # G 漏掉的真特征
    
    # 局部 FPR 分母：Stage 1 传给 Stage 2 的纯噪声总数
    negatives_in_B = len(selected_B_set - true_cate_set)
    
    fpr_local = fp / negatives_in_B if negatives_in_B > 0 else 0.0
    fnr = fn / len(true_cate_set) if len(true_cate_set) > 0 else 0.0
    
    return fpr_local, fnr, fp, fn