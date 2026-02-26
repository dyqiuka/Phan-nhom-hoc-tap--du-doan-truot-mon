import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    average_precision_score, confusion_matrix
)
import xgboost as xgb
import warnings

warnings.filterwarnings("ignore")

def prepare_training_data(df, target_col='is_pass'):
    """
    [Lõi MLOps] Chuẩn bị dữ liệu để đưa vào bộ não AI.
    - Chống Data Leakage bằng cách ném bỏ kết quả cuối kỳ (G3).
    - One-Hot Encoding biến đổi toàn bộ chữ thành số nhị phân (0/1).
    """
    print("-> [Supervised AI] Đang chuẩn bị dữ liệu huấn luyện...")
    
    cols_to_drop = [target_col, 'G3_mat', 'G3_por']
    cols_to_drop = [c for c in cols_to_drop if c in df.columns]
    
    X = df.drop(columns=cols_to_drop)
    y = df[target_col]
    
    X_encoded = pd.get_dummies(X, drop_first=True)
    
    print(f"   [+] Hoàn tất! Kích thước ma trận đặc trưng (Features): {X_encoded.shape}")
    return X_encoded, y

def run_supervised_experiment(X_train, X_test, y_train, y_test):
    """
    [Lõi MLOps - Tiêu chí D & E] Chạy đua các mô hình Baseline và Cải tiến.
    Tính toán đầy đủ các metric, đặc biệt là PR-AUC cho dữ liệu mất cân bằng.
    """
    print("-> [Modeling] Đang khởi động cuộc đua giữa các mô hình...")
    
    # Khai báo danh sách thí sinh (2 Baseline + 2 Cải tiến)
    models = {
        "Baseline 1: Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Baseline 2: Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Cải tiến 1: Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight='balanced'),
        "Cải tiến 2: XGBoost": xgb.XGBClassifier(n_estimators=150, learning_rate=0.05, max_depth=5, random_state=42, eval_metric='logloss')
    }
    
    results = []
    trained_models = {}
    
    # Cho các thí sinh đua nghiệm
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Lấy xác suất dự đoán để tính PR-AUC (Bắt buộc theo Rubric)
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_proba = y_pred
            
        # Tính toán Metrics sinh tử
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        pr_auc = average_precision_score(y_test, y_proba)
        
        results.append({
            "Mô hình": name,
            "Accuracy": round(acc, 4),
            "F1-Score": round(f1, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "PR-AUC": round(pr_auc, 4)
        })
        trained_models[name] = model
        
    results_df = pd.DataFrame(results)
    print("   [+] Hoàn tất huấn luyện và so sánh mô hình!")
    return results_df, trained_models

def get_confusion_matrix(model, X_test, y_test):
    """Hỗ trợ xuất Ma trận nhầm lẫn cho Tiêu chí G"""
    y_pred = model.predict(X_test)
    return confusion_matrix(y_test, y_pred)

def save_model(model, feature_names, save_dir):
    """
    [Lõi MLOps] Đóng gói và lưu trữ mô hình (Model Registry).
    """
    os.makedirs(save_dir, exist_ok=True)
    
    model_path = os.path.join(save_dir, "supervised_model.pkl")
    features_path = os.path.join(save_dir, "feature_names.pkl")
    
    joblib.dump(model, model_path)
    joblib.dump(feature_names, features_path)
    print(f"\n✅ [MLOps] Đã đóng gói Mô hình AI & Cấu trúc đặc trưng tại: {save_dir}")