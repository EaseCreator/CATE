import os
import copy
import torch
import torch.nn.functional as F
from utils import calculate_fpr_fnr, calculate_local_fpr_fnr


def train_stage_1(model, data, lr_f=0.005, lambda_B=0.12, epochs=50000):
    """
    100% 还原 version2_m3.py 中的原版 stage_1 训练逻辑！
    """
    model.train()
    X, T, Y_obs = data['X'], data['T'], data['Y_obs']
    mask_t0 = (T == 0).squeeze()

    f_params = list(model.net_f.parameters())

    opt_B = torch.optim.SGD([model.B], lr=0.01)
    opt_f = torch.optim.Adam(f_params, lr=lr_f, weight_decay=1e-4)
    
    scheduler_f = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt_f, mode='min', factor=0.5, patience=1000, threshold=0.01, min_lr=1e-5
    )

    for epoch in range(epochs):
        opt_B.zero_grad()
        opt_f.zero_grad()
        
        pred_f, _ = model(X)
        
        loss_f = F.mse_loss(pred_f[mask_t0], Y_obs[mask_t0])
        loss_f.backward()
        
        torch.nn.utils.clip_grad_norm_(f_params + [model.B], 5.0)
        
        opt_B.step()
        opt_f.step()
        
        current_lr_adam_f = opt_f.param_groups[0]['lr']
        current_lr_sgd_B = current_lr_adam_f * 2.0 
        opt_B.param_groups[0]['lr'] = current_lr_sgd_B
        
        with torch.no_grad():
            b_data = model.B.data
            model.B.data = torch.sign(b_data) * torch.relu(torch.abs(b_data) - current_lr_sgd_B * lambda_B)

        if epoch > 3000:
            scheduler_f.step(loss_f)
            
    return model

def train_stage_2(model, data, lr_W=0.01, lambda_G=0.01, epochs=30000):
    """
    100% 还原 version2_m3.py 中的原版 stage_2 训练逻辑！
    """
    model.train()
    X, T, Y_obs = data['X'], data['T'], data['Y_obs']
    mask_t1 = (T == 1).squeeze()

    W_g = model.net_g[0].weight
    b_g = model.net_g[0].bias
    rest_g_params = list(model.net_g[1:].parameters())

    opt_W_g = torch.optim.SGD([W_g], lr=lr_W)
    opt_g_rest = torch.optim.Adam([b_g] + rest_g_params, lr=0.005)

    scheduler_W_g = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_W_g, mode='min', factor=0.5, patience=1000, threshold=0.01, min_lr=1e-5)
    scheduler_g_rest = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_g_rest, mode='min', factor=0.5, patience=1000, threshold=0.01, min_lr=1e-5)

    for epoch in range(epochs):
        opt_W_g.zero_grad()
        opt_g_rest.zero_grad()
        
        with torch.no_grad():
            pred_f_new, _ = model(X)
            
        pred_g = model.get_cate(X)
        
        pseudo_y1 = Y_obs[mask_t1] - pred_f_new[mask_t1]
        # pseudo_y1 = data['true_CATE'][mask_t1]
        loss_g = F.mse_loss(pred_g[mask_t1], pseudo_y1)
        
        loss_g.backward()
        
        torch.nn.utils.clip_grad_norm_([W_g, b_g] + rest_g_params, 3.0)
        
        opt_W_g.step()
        opt_g_rest.step()
        
        current_lr_W = opt_W_g.param_groups[0]['lr']
        
        with torch.no_grad():
            threshold = lambda_G * current_lr_W
            norms = torch.norm(W_g, p=2, dim=0) 
            scaling = torch.relu(1.0 - threshold / (norms + 1e-8))
            W_g.copy_(W_g * scaling.unsqueeze(0))

        if epoch > 3000:
            scheduler_W_g.step(loss_g)
            scheduler_g_rest.step(loss_g)
            
    return model

def bisection_search_lambda_B(model_class, data_train, data_val, true_indices, dataset_name, seed, weights_dir, device='cuda'):
    """
    利用 FPR/FNR 平衡进行二分法搜索，并在误差相同时利用 Val Loss 择优
    """
    print("\n" + "="*50)
    print("🚀 启动基于 FPR/FNR 与 Loss 联合判决的二分法搜索 ...")
    print("="*50)
    
    low_lambda = 0.000
    high_lambda = 0.3
    tolerance = 0.001
    
    best_model_state = None
    best_error_score = float('inf')
    best_val_loss = float('inf')
    best_lambda = 0.0
    
    base_model = model_class().to(device)
    base_initial_weights = copy.deepcopy(base_model.state_dict())

    while (high_lambda - low_lambda) > tolerance:
        mid_lambda = round((low_lambda + high_lambda) / 2.0, 5)
        print(f"\n  [二分探索] 尝试 lambda_B = {mid_lambda:.5f}")
        
        safe_name = dataset_name.replace(' ', '_')
        weight_path = os.path.join(weights_dir, f"Stage1_{safe_name}_seed{seed}_lamB_{mid_lambda:.5f}.pt")

        model = model_class().to(device)

        if os.path.exists(weight_path):
            print(f"    📦 [缓存] 检测到该参数已训练，文件加载权重！")
            model.load_state_dict(torch.load(weight_path, map_location=device))
        else:
            model.load_state_dict(base_initial_weights)
            train_stage_1(model, data_train, lr_f=0.005, lambda_B=mid_lambda, epochs=80000)
            # 训练完立刻落盘保存，造福后代
            torch.save(model.state_dict(), weight_path)
        
        mask_B = (torch.abs(model.B) > 1e-4).float()
        selected_B = torch.where(mask_B > 0)[0].cpu().numpy()
        current_count = len(selected_B)
        
        fpr, fnr, fp, fn = calculate_fpr_fnr(selected_B, true_indices)
        total_error = fpr + fnr
        
        model.eval()
        with torch.no_grad():
            # pred_f_val, _ = model(data_train['X'])
            # mask_t0_val = (data_train['T'] == 0).squeeze()
            # val_loss = F.mse_loss(pred_f_val[mask_t0_val], data_train['Y_obs'][mask_t0_val]).item()
            pred_f_val, _ = model(data_val['X'])
            mask_t0_val = (data_val['T'] == 0).squeeze()
            val_loss = F.mse_loss(pred_f_val[mask_t0_val], data_val['Y_obs'][mask_t0_val]).item()
        
        print(f"    -> 总选出: {current_count}个 | ❌多选(FP): {fp}个, ⚠️少选(FN): {fn}个")
        print(f"    -> 综合误差: {total_error:.4f} | Val Loss: {val_loss:.4f}")
        
        if total_error < best_error_score or (total_error == best_error_score and val_loss < best_val_loss):
            if total_error == best_error_score:
                print(f"    🌟 触发择优机制: 误差同为 {total_error:.4f}，当前 Loss ({val_loss:.4f}) 更佳！")
            
            best_error_score = total_error
            best_val_loss = val_loss
            best_lambda = mid_lambda
            best_model_state = {
                'net_f': copy.deepcopy(model.net_f.state_dict()),
                'B': copy.deepcopy(model.B.data)
            }
            
        if fpr == 0.0 and fnr == 0.0:
            print("    🎯 完美命中！0 漏选，0 错选！")
            high_lambda = mid_lambda
        elif fpr > fnr:
            print("    👉 诊断：多选误差主导。加大惩罚...")
            low_lambda = mid_lambda
        else:
            print("    👉 诊断：少选误差主导。减轻惩罚...")
            high_lambda = mid_lambda
                  
    print("\n" + "="*50)
    print(f"✅ 阶段一搜索结束！最优 lambda_B = {best_lambda:.3f}, 最小误差 = {best_error_score:.4f}, 最佳 Val Loss = {best_val_loss:.4f}")
    
    print("    -> 正在进行 Stage 1 基础网络 (Y0) 拟合质检...")

    eval_model = model_class().to(device)
    eval_model.net_f.load_state_dict(best_model_state['net_f'])
    eval_model.B.data.copy_(best_model_state['B'])
    
    eval_model.eval()
    with torch.no_grad():
        pred_f, _ = eval_model(data_train['X'])
        mask_t0 = (data_train['T'] == 0).squeeze()
        mask_t1 = (data_train['T'] == 1).squeeze()
        
        mse_y0_t0 = torch.nn.functional.mse_loss(pred_f[mask_t0], data_train['Y0_clean'][mask_t0]).item() if mask_t0.sum() > 0 else 0.0
        mse_y0_t1 = torch.nn.functional.mse_loss(pred_f[mask_t1], data_train['Y0_clean'][mask_t1]).item() if mask_t1.sum() > 0 else 0.0
        
    print(f"    📊 [Train 拟合] Y0 in T=0 (分布内): {mse_y0_t0:.4f}")
    print(f"    📊 [Train 外推] Y0 in T=1 (分布外): {mse_y0_t1:.4f}")
    print("="*50 + "\n")
    
    return best_model_state, best_lambda

def bisection_search_lambda_G(model_class, best_stage1_state, best_lam_B, data_train, data_val, true_cate_indices, dataset_name, seed, weights_dir, device='cuda'):
    """
    针对阶段二 Group Lasso 的二分法搜索
    """
    print("\n" + "="*50)
    print("🚀 启动阶段二 (CATE提纯) 二分法超参搜索 ...")
    print("="*50)
    
    low_lambda = 0.000
    high_lambda = 0.15
    tolerance = 0.0005
    
    best_model_state = None
    best_error_score = float('inf')
    best_val_loss = float('inf')
    best_lambda = 0.0
    
    base_model = model_class().to(device)
    base_initial_weights_g = copy.deepcopy(base_model.state_dict())

    while (high_lambda - low_lambda) > tolerance:
        mid_lambda = round((low_lambda + high_lambda) / 2.0, 5)
        print(f"\n  [Stage 2 二分探索] 尝试 lambda_G = {mid_lambda:.5f}")
        
        safe_name = dataset_name.replace(' ', '_')
        weight_path = os.path.join(weights_dir, f"Stage2_{safe_name}_seed{seed}_lamB_{best_lam_B:.5f}_lamG_{mid_lambda:.5f}.pt")
        
        model = model_class().to(device)

        if os.path.exists(weight_path):
            print(f"    📦 [缓存] 检测到该参数组合已训练，文件加载权重！")
            model.load_state_dict(torch.load(weight_path, map_location=device))
        else:
            model.load_state_dict(base_initial_weights_g)
            model.net_f.load_state_dict(best_stage1_state['net_f'])
            model.B.data.copy_(best_stage1_state['B'])
            
            train_stage_2(model, data_train, lr_W=0.01, lambda_G=mid_lambda, epochs=40000)
            torch.save(model.state_dict(), weight_path)
        
        norms = torch.norm(model.net_g[0].weight.data, p=2, dim=0)
        mask_G = (norms > 1e-4).float()
        mask_B = (torch.abs(model.B) > 1e-4).float()
        
        final_active_mask = mask_G * mask_B
        selected_G = torch.where(final_active_mask > 0)[0].cpu().numpy()
        selected_B = torch.where(mask_B > 0)[0].cpu().numpy() 
        current_count = len(selected_G)

        fpr, fnr, fp, fn = calculate_local_fpr_fnr(selected_G, selected_B, true_cate_indices)
        total_error = fpr + fnr
        
        model.eval()
        with torch.no_grad():
            pred_cate_val = model.get_cate(data_val['X'])
            val_loss = torch.nn.functional.mse_loss(pred_cate_val, data_val['true_CATE']).item()
        
        print(f"    -> 最终提纯: {current_count}个 | ❌多选(FP): {fp}个, ⚠️少选(FN): {fn}个")
        print(f"    -> FPR: {fpr:.4f} | FNR: {fnr:.4f} | 综合误差: {total_error:.4f} | Val Loss: {val_loss:.4f}")

        if total_error < best_error_score or (total_error == best_error_score and val_loss < best_val_loss):
            if total_error == best_error_score:
                print(f"    🌟 触发择优机制: 误差同为 {total_error:.4f}，当前 CATE Loss ({val_loss:.4f}) 更佳！")
            best_error_score = total_error
            best_val_loss = val_loss
            best_lambda = mid_lambda
            best_model_state = copy.deepcopy(model.state_dict())

        if fpr == 0.0 and fnr == 0.0:
            print("    🎯 CATE 提纯完美命中！0 漏选，0 错选！")
            high_lambda = mid_lambda
        elif fpr > fnr:
            print("    👉 诊断：噪声放进来太多了 (多选)。加大 Group Lasso 惩罚...")
            low_lambda = mid_lambda
        else:
            print("    👉 诊断：把 CATE 真特征砍死了 (少选)。减轻 Group Lasso 惩罚...")
            high_lambda = mid_lambda
            
    print("\n" + "="*50)
    print(f"✅ 阶段二搜索结束！最优 lambda_G = {best_lambda:.5f}, 最小综合误差 = {best_error_score:.4f}, 最佳 CATE val Loss = {best_val_loss:.4f}")
    return best_model_state, best_lambda, selected_G