import numpy as np
import torch

def generate_data_m1_hierarchical(n_samples=3000, p_features=500):
    rho = 0.5
    i, j = np.indices((p_features, p_features))
    cov_matrix = rho ** np.abs(i - j)
    X_np = np.random.multivariate_normal(np.zeros(p_features), cov_matrix, n_samples)
    X = torch.tensor(X_np, dtype=torch.float32)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)

    beta1 = torch.zeros(p_features, 1)
    beta1[:50, 0] = torch.FloatTensor(50).uniform_(2.0, 2.5)
    Y0_clean = torch.mm(X, beta1)

    term1 = X[:, 0]**2 + torch.exp(X[:, 1] + X[:, 2]/2.0) + X[:, 3]**3 - X[:, 4]
    term2 = torch.sum(torch.sin(X[:, 5:20]) + X[:, 5:20], dim=1)
    true_CATE = (term1 + term2).view(-1, 1)

    n_unvisited = int(n_samples * 0.75)
    logits = X[:, 0:10].mean(dim=1)
    prob_T = torch.zeros(n_samples)
    prob_T[n_unvisited:] = torch.sigmoid(logits[n_unvisited:]) 
    T = torch.bernoulli(prob_T).view(-1, 1)

    Y1_clean = Y0_clean + true_CATE
    Y0 = Y0_clean + torch.randn(n_samples, 1) * 1.5
    Y1 = Y1_clean + torch.randn(n_samples, 1) * 1.5
    
    Y_obs = T * Y1 + (1 - T) * Y0
    
    true_y0_indices = list(range(50))
    true_cate_indices = list(range(20))
    
    return X, T, Y_obs, Y0_clean, true_CATE, true_y0_indices, true_cate_indices

def generate_data_m2_hierarchical(n_samples=3000, p_features=500):
    rho = 0.5
    i, j = np.indices((p_features, p_features))
    cov_matrix = rho ** np.abs(i - j)
    X_np = np.random.multivariate_normal(np.zeros(p_features), cov_matrix, n_samples)
    X = torch.tensor(X_np, dtype=torch.float32)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)

    beta1 = torch.zeros(p_features, 1)
    beta1[:50, 0] = torch.FloatTensor(50).uniform_(2.0, 2.5)
    XB1 = torch.mm(X, beta1)
    
    mask_positive = (XB1 > 0).float()
    mask_negative = (XB1 <= 0).float()
    Y0_clean = torch.sqrt(XB1 * mask_positive) - (XB1 * mask_negative)

    beta2 = torch.zeros(p_features, 1)
    choices = torch.tensor([0.25, 0.5])
    indices = torch.randint(0, 2, (20,))
    beta2[:20, 0] = choices[indices]
    XB2 = torch.mm(X, beta2)
    
    Y2_term1 = torch.sin(0.05 * XB2)
    Y2_term2 = torch.max(XB2, 0.2 * XB2)
    true_CATE = Y2_term1 + Y2_term2

    n_unvisited = int(n_samples * 0.75)
    logits = X[:, 0:10].mean(dim=1)
    prob_T = torch.zeros(n_samples)
    prob_T[n_unvisited:] = torch.sigmoid(logits[n_unvisited:]) 
    T = torch.bernoulli(prob_T).view(-1, 1)

    Y1_clean = Y0_clean + true_CATE
    Y0 = Y0_clean + torch.randn(n_samples, 1) * 1.5
    Y1 = Y1_clean + torch.randn(n_samples, 1) * 1.5
    Y_obs = T * Y1 + (1 - T) * Y0

    true_y0_indices = list(range(50))
    true_cate_indices = list(range(20))

    return X, T, Y_obs, Y0_clean, true_CATE, true_y0_indices, true_cate_indices

def generate_data_m3_hierarchical(n_samples=60000, p_features=500):
    rho = 0.5
    i, j = np.indices((p_features, p_features))
    cov_matrix = rho ** np.abs(i - j)
    X_np = np.random.multivariate_normal(np.zeros(p_features), cov_matrix, n_samples)
    X = torch.tensor(X_np, dtype=torch.float32)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)

    beta1 = torch.zeros(p_features, 1)
    beta1[:50, 0] = torch.FloatTensor(50).uniform_(1.0, 2.0)
    XB1 = torch.mm(X, beta1)
    term_exp = torch.exp(X[:, 0] + X[:, 1]).view(-1, 1)
    term_cos = torch.cos(X[:, 2] * X[:, 3] * X[:, 4]).view(-1, 1)
    Y0_clean = XB1 + term_exp + term_cos

    beta2 = torch.zeros(p_features, 1)
    beta2[:20, 0] = torch.FloatTensor(20).uniform_(0.75, 1.25)
    XB2 = torch.mm(X, beta2)
    true_CATE = torch.exp(0.1 * XB2)

    center_dist = X[:, 0:10].mean(dim=1) 
    original_prob = torch.exp(- ((center_dist - 0.5) ** 2)) 
    prob_T = original_prob * 0.1
    T = torch.bernoulli(prob_T).view(-1, 1)

    Y1_clean = Y0_clean + true_CATE
    Y0 = Y0_clean + torch.randn(n_samples, 1) * 1.5
    Y1 = Y1_clean + torch.randn(n_samples, 1) * 1.5
    Y_obs = T * Y1 + (1 - T) * Y0

    true_y0_indices = list(range(50))
    true_cate_indices = list(range(20))

    return X, T, Y_obs, Y0_clean, true_CATE, true_y0_indices, true_cate_indices

def generate_data_m4_hierarchical(n_samples=70000, p_features=500):
    rho = 0.5
    i, j = np.indices((p_features, p_features))
    cov_matrix = rho ** np.abs(i - j)
    X_np = np.random.multivariate_normal(np.zeros(p_features), cov_matrix, n_samples)
    X = torch.tensor(X_np, dtype=torch.float32)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)

    term1 = X[:, 0]**2
    term2 = 2 * torch.sin(X[:, 1] + X[:, 2] / (torch.abs(X[:, 3]) + 0.1))
    term3 = X[:, 4] - X[:, 5] + torch.abs(X[:, 6])
    term4 = torch.sum(X[:, 7:50] + torch.exp(0.01 * X[:, 7:50]), dim=1)
    Y0_clean = (term1 + term2 + term3 + term4).view(-1, 1)

    cate_term1 = 0.01 * X[:, 0] + X[:, 1]**2
    cate_term2 = torch.sum(torch.cos(X[:, 2:12]), dim=1)
    cate_term3 = -0.1 * torch.sum(X[:, 5:20], dim=1)
    true_CATE = (cate_term1 + cate_term2 + cate_term3).view(-1, 1)

    logits = X[:, 0:10].mean(dim=1)
    original_prob = torch.sigmoid(logits) 
    prob_T = original_prob * 0.2
    T = torch.bernoulli(prob_T).view(-1, 1)

    Y1_clean = Y0_clean + true_CATE
    Y0 = Y0_clean + torch.randn(n_samples, 1) * 1.5
    Y1 = Y1_clean + torch.randn(n_samples, 1) * 1.5
    Y_obs = T * Y1 + (1 - T) * Y0

    true_y0_indices = list(range(50))
    true_cate_indices = list(range(20))

    return X, T, Y_obs, Y0_clean, true_CATE, true_y0_indices, true_cate_indices