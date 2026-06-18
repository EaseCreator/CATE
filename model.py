import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 2. 结构化旁路网络
# ==========================================
class DualGateCausalNet(nn.Module):
    def __init__(self, input_dim=500, hidden_dim_f=128, hidden_dim_g=64): # 恢复参数
        super().__init__()
        self.B = nn.Parameter(torch.ones(input_dim) * 0.5) 
        
        self.net_f = nn.Sequential(
            nn.Linear(input_dim, hidden_dim_f),
            nn.ReLU(),
            nn.Linear(hidden_dim_f, hidden_dim_f),
            nn.ReLU(),
            nn.Linear(hidden_dim_f, hidden_dim_f),
            nn.ReLU(),
            nn.Linear(hidden_dim_f, hidden_dim_f),
            nn.ReLU(),
            nn.Linear(hidden_dim_f, 1)
        )
        
        self.net_g = nn.Sequential(
            nn.Linear(input_dim, hidden_dim_g),
            nn.ReLU(),
            nn.Linear(hidden_dim_g, hidden_dim_g),
            nn.ReLU(),
            nn.Linear(hidden_dim_g, hidden_dim_g),
            nn.ReLU(),
            nn.Linear(hidden_dim_g, hidden_dim_g),
            nn.ReLU(),
            nn.Linear(hidden_dim_g, 1)
        )

        nn.init.xavier_uniform_(self.net_g[0].weight, gain=1.0)

    def forward(self, x):
        x_base = x * self.B
        f_x = self.net_f(x_base)
        g_x = self.net_g(x * self.B.detach())
        return f_x, g_x
        
    def get_cate(self, x):
        return self.net_g(x * self.B.detach())
    
# ==========================================
# 2. 结构化旁路网络  M3 用
# ==========================================
# class DualGateCausalNet(nn.Module):
#     def __init__(self, input_dim=500, hidden_dim_f=64, hidden_dim_g=32):
#         super().__init__()
#         self.B = nn.Parameter(torch.ones(input_dim) * 0.5) 
        
#         self.net_f = nn.Sequential(
#             nn.Linear(input_dim, hidden_dim_f),
#             nn.ReLU(),
#             nn.Linear(hidden_dim_f, hidden_dim_f),
#             nn.ReLU(),
#             nn.Linear(hidden_dim_f, hidden_dim_f),
#             nn.ReLU(),
#             nn.Linear(hidden_dim_f, hidden_dim_f),
#             nn.ReLU(),
#             nn.Linear(hidden_dim_f, 1)
#         )
        
#         self.net_g = nn.Sequential(
#             nn.Linear(input_dim, hidden_dim_g),
#             nn.ReLU(),
#             nn.Linear(hidden_dim_g, hidden_dim_g),
#             nn.ReLU(),
#             nn.Linear(hidden_dim_g, hidden_dim_g),
#             nn.ReLU(),
#             nn.Linear(hidden_dim_g, hidden_dim_g),
#             nn.ReLU(),
#             nn.Linear(hidden_dim_g, 1)
#         )

#         nn.init.xavier_uniform_(self.net_g[0].weight, gain=1.0)

#     def forward(self, x):
#         x_base = x * self.B
#         f_x = self.net_f(x_base)
#         g_x = self.net_g(x * self.B.detach())
#         return f_x, g_x
        
#     def get_cate(self, x):
#         return self.net_g(x * self.B.detach())
    