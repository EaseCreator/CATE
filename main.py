import os
import time
import torch
import argparse
import copy
import numpy as np
import pandas as pd
from utils import set_all_seeds, prepare_data_splits
from train import bisection_search_lambda_B, bisection_search_lambda_G, train_stage_1, train_stage_2
from data_generator import generate_data_m3_hierarchical, generate_data_m4_hierarchical
from model import DualGateCausalNet
from utils import calculate_fpr_fnr, calculate_local_fpr_fnr

def evaluate_metrics(model, data_split):
    """通用评估器：全面计算全局、T=0组、T=1组的真实误差"""
    model.eval()
    with torch.no_grad():
        pred_f, _ = model(data_split['X']) 
        pred_cate = model.get_cate(data_split['X'])
        
        mask_t0 = (data_split['T'] == 0).squeeze()
        mask_t1 = (data_split['T'] == 1).squeeze()
        
        mse_y0_t0 = torch.nn.functional.mse_loss(pred_f[mask_t0], data_split['Y0_clean'][mask_t0]).item() if mask_t0.sum() > 0 else 0.0
        mse_y0_t1 = torch.nn.functional.mse_loss(pred_f[mask_t1], data_split['Y0_clean'][mask_t1]).item() if mask_t1.sum() > 0 else 0.0
        
        return {
            "y0_all": torch.nn.functional.mse_loss(pred_f, data_split['Y0_clean']).item(),
            "y0_t0": mse_y0_t0,
            "y0_t1": mse_y0_t1,
            "cate_all": torch.nn.functional.mse_loss(pred_cate, data_split['true_CATE']).item()
        }

def main(manual_lam_B=None, manual_lam_G=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[系统] 当前计算设备: {device}")
    
    RESULTS_DIR = "./experiment_results"
    os.makedirs(RESULTS_DIR, exist_ok=True)

    WEIGHTS_DIR = "./weights"
    os.makedirs(WEIGHTS_DIR, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    
    experiments = [
        # {"name": "Hierarchical M3", "generator": generate_data_m3_hierarchical},
        {"name": "Hierarchical M4", "generator": generate_data_m4_hierarchical}
    ]
    
    final_report = []

    for exp in experiments:
        dataset_name = exp["name"]
        gen_fn = exp["generator"]
        
        print("\n" + "="*60)
        print(f"🚀 二阶段模型训练: {dataset_name}")
        print("="*60)
        
        safe_dataset_name = dataset_name.replace(" ", "_")
        seed_csv_path = os.path.join(RESULTS_DIR, f"{safe_dataset_name}_seeds_{timestamp}.csv")

        seed_results = []
        
        NUM_SEEDS = 5  
        SEED_LIST = [2]

        for seed in range(NUM_SEEDS):
            print(f"\n" + "-"*40)
            print(f"📍 当前进度: Random Seed = {seed}")
            print("-"*40)
            
            if os.path.exists(seed_csv_path):
                existing_df = pd.read_csv(seed_csv_path)
                if seed in existing_df['Seed'].values:
                    print(f"    ⏭️ 检测到 Seed {seed} 数据已在文件内，直接跳过训练！")
                    past_res = existing_df[existing_df['Seed'] == seed].iloc[0].to_dict()
                    seed_results.append(past_res)
                    continue

            set_all_seeds(seed)
            X_full, T_full, Y_obs_full, Y0_clean_full, true_CATE_full, true_y0_idx, true_cate_idx = gen_fn()

            data_train, data_val, data_test = prepare_data_splits(
                X_full, T_full, Y_obs_full, Y0_clean_full, true_CATE_full, seed, device
            )
            
            # ==============================================================
            # 🎯 自动化阶段一: 搜索最佳 lambda_B，跑原版 stage_1
            # ==============================================================
            safe_dataset_name = dataset_name.replace(' ', '_')
            
            if manual_lam_B is not None:
                manual_lam_B = round(manual_lam_B, 5) 
                print(f"    🛠️ [手动模式] 指定 lambda_B = {manual_lam_B:.5f}")
                
                weight_path_1 = os.path.join(WEIGHTS_DIR, f"Stage1_{safe_dataset_name}_seed{seed}_lamB_{manual_lam_B:.5f}.pt")
                model_b = DualGateCausalNet().to(device)
                
                if os.path.exists(weight_path_1):
                    print(f"      📦 [缓存命中] 瞬间加载 Stage 1 权重: {weight_path_1}")
                    model_b.load_state_dict(torch.load(weight_path_1, map_location=device))
                else:
                    train_stage_1(model_b, data_train, lr_f=0.005, lambda_B=manual_lam_B, epochs=80000)
                    torch.save(model_b.state_dict(), weight_path_1)
                    
                best_lam_B = manual_lam_B
                best_stage1_state = {
                    'net_f': copy.deepcopy(model_b.net_f.state_dict()),
                    'B': copy.deepcopy(model_b.B.data)
                }
            else:
                best_stage1_state, best_lam_B = bisection_search_lambda_B(
                    model_class=DualGateCausalNet,
                    data_train=data_train, 
                    data_val=data_val, 
                    true_indices=true_y0_idx,
                    dataset_name=dataset_name,
                    seed=seed,
                    weights_dir=WEIGHTS_DIR,
                    device=device
                )
            
            # ==============================================================
            # 🎯 阶段二: CATE 提纯 (带缓存双模)
            # ==============================================================
            if manual_lam_G is not None:
                manual_lam_G = round(manual_lam_G, 5)
                print(f"    🛠️ [手动模式] 指定 lambda_G = {manual_lam_G:.5f}")
                
                weight_path_2 = os.path.join(WEIGHTS_DIR, f"Stage2_{safe_dataset_name}_seed{seed}_lamB_{best_lam_B:.5f}_lamG_{manual_lam_G:.5f}.pt")
                model_g = DualGateCausalNet().to(device)
                
                if os.path.exists(weight_path_2):
                    print(f"      📦 [缓存命中] 瞬间加载 Stage 2 权重: {weight_path_2}")
                    model_g.load_state_dict(torch.load(weight_path_2, map_location=device))
                else:
                    model_g.net_f.load_state_dict(best_stage1_state['net_f'])
                    model_g.B.data.copy_(best_stage1_state['B'])
                    train_stage_2(model_g, data_train, lr_W=0.01, lambda_G=manual_lam_G, epochs=30000)
                    torch.save(model_g.state_dict(), weight_path_2)
                    
                best_lam_G = manual_lam_G
                best_stage2_state = copy.deepcopy(model_g.state_dict())
            else:
                best_stage2_state, best_lam_G, selected_G = bisection_search_lambda_G(
                    model_class=DualGateCausalNet,
                    best_stage1_state=best_stage1_state,
                    best_lam_B=best_lam_B,
                    data_train=data_train,
                    data_val=data_val,
                    true_cate_indices=true_cate_idx,
                    dataset_name=dataset_name,
                    seed=seed,
                    weights_dir=WEIGHTS_DIR,
                    device=device
                )

            final_model = DualGateCausalNet().to(device)
            final_model.load_state_dict(best_stage2_state)
            
            res_train = evaluate_metrics(final_model, data_train)
            res_val = evaluate_metrics(final_model, data_val)
            res_test = evaluate_metrics(final_model, data_test) 
            
            norms = torch.norm(final_model.net_g[0].weight.data, p=2, dim=0)
            mask_G = (norms > 1e-4).float()
            mask_B = (torch.abs(final_model.B) > 1e-4).float()
            
            final_selected_G = torch.where(mask_G * mask_B > 0)[0].cpu().numpy()
            final_selected_B = torch.where(mask_B > 0)[0].cpu().numpy()
            
            fpr_cate, fnr_cate, fp_cate, fn_cate = calculate_fpr_fnr(final_selected_G, true_cate_idx)
            fpr_y0, fnr_y0, fp_y0, fn_y0 = calculate_fpr_fnr(final_selected_B, true_y0_idx)
            
            print(f"\n[Seed {seed} Report] lam_B={best_lam_B:.3f}, lam_G={best_lam_G:.3f} | Selected: {len(final_selected_G)}")
            print(f"    -> [Feature] CATE FPR: {fpr_cate:.4f} | CATE FNR: {fnr_cate:.4f}")
            print(f"    -> [Y0 Baseline] Train (All/T=0/T=1): {res_train['y0_all']:.4f} / {res_train['y0_t0']:.4f} / {res_train['y0_t1']:.4f}")
            print(f"    -> [CATE] Train MSE: {res_train['cate_all']:.4f} | Val MSE: {res_val['cate_all']:.4f} | Test MSE: {res_test['cate_all']:.4f}")
           
            current_res = {
                "Seed": seed,
                "Lambda_B": best_lam_B,
                "Lambda_G": best_lam_G,
                "Selected_Num": len(final_selected_G),
                "FPR_CATE": fpr_cate,
                "FNR_CATE": fnr_cate,
                "FPR_Y0": fpr_y0,
                "FNR_Y0": fnr_y0, 
                "Tr_Y0_All": res_train['y0_all'],
                "Tr_Y0_T0": res_train['y0_t0'],
                "Tr_Y0_T1": res_train['y0_t1'],
                "Te_CATE": res_test['cate_all']
            }
            seed_results.append(current_res)
            
            df_current = pd.DataFrame([current_res])
            if not os.path.exists(seed_csv_path):
                df_current.to_csv(seed_csv_path, mode='w', index=False)
                print(f"    📁 [新建存档] Seed {seed} 数据已写入全新文件: {seed_csv_path}")
            else:
                df_current.to_csv(seed_csv_path, mode='a', header=False, index=False)
                print(f"    💾 [无损追加] Seed {seed} 数据已追加在文件末尾: {seed_csv_path}")

        # ==========================================
        # 统计该数据集均值与方差 (提取你需要的最核心指标入表)
        # ==========================================
        metrics = {
            "Tr_Y0_T0": [res["Tr_Y0_T0"] for res in seed_results],
            "Tr_Y0_T1": [res["Tr_Y0_T1"] for res in seed_results],
            "Te_CATE": [res["Te_CATE"] for res in seed_results],
            "Feat": [res["Selected_Num"] for res in seed_results],
            "FPR_CATE": [res["FPR_CATE"] for res in seed_results], # 🚀 加入统计
            "FNR_CATE": [res["FNR_CATE"] for res in seed_results]  # 🚀 加入统计
        }
        
        final_report.append({
            "Dataset": dataset_name,
            "Train Y0 (T=0)": f"{np.mean(metrics['Tr_Y0_T0']):.4f} ± {np.std(metrics['Tr_Y0_T0']):.4f}",
            "Train Y0 (T=1)": f"{np.mean(metrics['Tr_Y0_T1']):.4f} ± {np.std(metrics['Tr_Y0_T1']):.4f}",
            "Test CATE (Y1)": f"{np.mean(metrics['Te_CATE']):.4f} ± {np.std(metrics['Te_CATE']):.4f}",
            "Features": f"{np.mean(metrics['Feat']):.1f} ± {np.std(metrics['Feat']):.1f}",
            "CATE FPR": f"{np.mean(metrics['FPR_CATE']):.4f} ± {np.std(metrics['FPR_CATE']):.4f}", # 🚀 入表
            "CATE FNR": f"{np.mean(metrics['FNR_CATE']):.4f} ± {np.std(metrics['FNR_CATE']):.4f}"  # 🚀 入表
        })

    print("\n" + "="*100)
    print("🏆 二阶段实验结论 (含分布内外推检验) 🏆".center(90))
    print("="*100)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 200)
    df_report = pd.DataFrame(final_report)
    print(df_report.to_string(index=False))
    print("="*100)

    final_csv_path = os.path.join(RESULTS_DIR, f"Final_Report_{timestamp}.csv")
    df_report.to_csv(final_csv_path, index=False)
    print(f"\n🏆 实验汇总已安全保存至: {final_csv_path}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="双阶段训练框架")
    
    parser.add_argument("--lam_b", type=float, default=None, help="手动指定阶段一的惩罚系数 (例如: 0.150)")
    parser.add_argument("--lam_g", type=float, default=None, help="手动指定阶段二的惩罚系数 (例如: 0.037)")
    
    args = parser.parse_args()
    
    main(manual_lam_B=args.lam_b, manual_lam_G=args.lam_g)