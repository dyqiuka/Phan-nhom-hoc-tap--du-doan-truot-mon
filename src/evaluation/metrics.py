import os
import json
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    roc_auc_score,
    average_precision_score, # <-- [VÁ LỖ HỔNG] Import metric sinh tử PR-AUC
    classification_report
)

def evaluate_classification(y_true, y_pred, y_prob=None, model_name="AI_Model"):
    """
    [Lõi MLOps] Tính toán toàn bộ các chỉ số đo lường hiệu năng của mô hình phân loại.
    Bổ sung PR-AUC theo đúng Rubric chuẩn của Đề tài 15 (Chuyên trị Imbalanced Data).
    """
    print(f"\n-> [Giám khảo] Đang đánh giá hiệu năng mô hình: {model_name.upper()}...")
    
    metrics = {
        "model_name": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0))
    }
    
    # Tính ROC-AUC và PR-AUC nếu model có hỗ trợ predict_proba (xuất ra xác suất)
    if y_prob is not None:
        try:
            # Lấy xác suất của lớp Positive (lớp 1 - Đỗ)
            if len(y_prob.shape) > 1:
                prob_positive = y_prob[:, 1] 
            else:
                prob_positive = y_prob
                
            metrics["roc_auc"] = float(roc_auc_score(y_true, prob_positive))
            
            # --- VÁ LỖ HỔNG RUBRIC: TÍNH PR-AUC TẠI ĐÂY ---
            metrics["pr_auc"] = float(average_precision_score(y_true, prob_positive))
            
        except Exception as e:
            print(f"   [Cảnh báo] Không thể tính ROC-AUC / PR-AUC: {e}")
            metrics["roc_auc"] = None
            metrics["pr_auc"] = None
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None

    # In báo cáo nhanh ra màn hình
    print("-" * 40)
    print(f"KẾT QUẢ KIỂM TOÁN: {model_name}")
    print("-" * 40)
    for k, v in metrics.items():
        if k == "model_name":
            continue
        if isinstance(v, float):
            # Làm nổi bật dòng PR-AUC để giảng viên dễ nhìn thấy
            marker = "🔥" if k == "pr_auc" else " +"
            print(f"  {marker} {k.upper():<10}: {v*100:.2f}%")
        else:
            print(f"   + {k.upper():<10}: {v}")
    print("-" * 40)
    
    return metrics

def generate_detailed_report(y_true, y_pred):
    """
    Sinh ra báo cáo phân loại chi tiết (Classification Report) của Scikit-learn
    để Hội đồng thấy rõ hiệu năng trên từng nhóm (Đỗ riêng, Trượt riêng).
    """
    print("\n-> BÁO CÁO CHI TIẾT TỪNG NHÓM (CLASS-LEVEL REPORT):")
    report = classification_report(y_true, y_pred, target_names=['Trượt (0)', 'Đỗ (1)'])
    print(report)
    return report

def save_metrics(metrics_dict, save_dir, filename="evaluation_metrics.json"):
    """
    [Lõi MLOps] Lưu trữ kết quả đánh giá thành file JSON.
    Điều này giúp theo dõi lịch sử huấn luyện (Experiment Tracking) 
    và dễ dàng lấy số liệu đưa vào báo cáo Word/PDF cuối kỳ.
    """
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, filename)
    
    # Đọc file cũ nếu có để nối thêm kết quả (Tránh ghi đè mất kết quả model trước)
    all_metrics = []
    if os.path.exists(filepath):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                all_metrics = json.load(f)
                if not isinstance(all_metrics, list):
                    all_metrics = [all_metrics]
        except json.JSONDecodeError:
            all_metrics = []

    # Cập nhật hoặc thêm mới kết quả của model hiện tại
    updated = False
    for i, m in enumerate(all_metrics):
        if m.get("model_name") == metrics_dict.get("model_name"):
            all_metrics[i] = metrics_dict
            updated = True
            break
            
    if not updated:
        all_metrics.append(metrics_dict)

    # Ghi file
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(all_metrics, f, indent=4, ensure_ascii=False)
        
    print(f"✅ [MLOps] Đã lưu vĩnh viễn sổ điểm vào: {filepath}")