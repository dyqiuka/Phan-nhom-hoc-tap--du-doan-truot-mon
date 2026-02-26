import pandas as pd
import numpy as np
import copy
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.base import clone
import warnings

warnings.filterwarnings("ignore")

def simulate_unlabeled_data(X, y, label_percent=0.2):
    """
    [Lõi MLOps] Giả lập môi trường thiếu nhãn (Mô phỏng thực tế).
    Chia tập dữ liệu thành 2 phần: Một phần nhỏ CÓ NHÃN (Labeled) và một phần lớn BỊ CHE NHÃN (Unlabeled).
    """
    X_labeled, X_unlabeled, y_labeled, y_actual_hidden = train_test_split(
        X, y, train_size=label_percent, stratify=y, random_state=42
    )
    return X_labeled, y_labeled, X_unlabeled, y_actual_hidden

def self_training_loop(X_labeled, y_labeled, X_unlabeled, base_model, confidence_threshold=0.8, max_iter=10):
    """
    [Vũ khí bí mật] Thuật toán Self-Training (Tự huấn luyện):
    1. Máy học từ lượng nhỏ sinh viên đã biết điểm Đỗ/Trượt.
    2. Máy tự đi đoán điểm cho nhóm sinh viên chưa biết kết quả.
    3. Lọc ra những sinh viên máy đoán tự tin nhất (Xác suất >= 80%) tạo thành "Nhãn giả" (Pseudo-labels).
    4. Trộn Nhãn giả vào tập gốc và học lại từ đầu. Lặp lại cho đến khi hết dữ liệu!
    """
    model = clone(base_model)
    
    X_l = X_labeled.copy()
    y_l = y_labeled.copy()
    X_u = X_unlabeled.copy()
    
    iteration = 0
    print(f"   [+] Bắt đầu Self-Training. Tập nhãn gốc: {len(X_l)} SV. Tập chưa nhãn: {len(X_u)} SV.")
    
    while len(X_u) > 0 and iteration < max_iter:
        model.fit(X_l, y_l)
        probs = model.predict_proba(X_u)
        
        max_probs = probs.max(axis=1)
        confident_mask = max_probs >= confidence_threshold
        
        if not confident_mask.any():
            print(f"      -> Vòng {iteration+1}: Không có dự đoán nào đạt độ tự tin >= {confidence_threshold*100}%. Dừng sớm!")
            break
            
        pseudo_labels = probs.argmax(axis=1)[confident_mask]
        confident_X = X_u[confident_mask]
        
        X_l = pd.concat([X_l, confident_X])
        y_l = pd.concat([y_l, pd.Series(pseudo_labels, index=confident_X.index)])
        X_u = X_u[~confident_mask]
        
        iteration += 1
        print(f"      -> Vòng {iteration}: Máy tự tin gán thêm {len(confident_X)} Nhãn giả. Tập học tăng lên {len(X_l)} SV.")
        
    model.fit(X_l, y_l)
    return model

def run_semi_supervised_experiment(X_train, y_train, X_test, y_test, base_model):
    """
    [Lõi MLOps] Chạy kịch bản so sánh thực nghiệm (Experiment Tracking)
    Máy sẽ tự động thử nghiệm cắt nhãn từ 10% đến 50% để chứng minh Self-Training luôn thắng.
    """
    print("-> [Semi-Supervised] Đang chạy thực nghiệm đối đầu: Supervised Baseline vs Self-Training...")
    
    percentages = [0.1, 0.2, 0.3, 0.4, 0.5] 
    results = []
    
    for pct in percentages:
        print(f"\n--- THỬ NGHIỆM VỚI {int(pct*100)}% DỮ LIỆU CÓ NHÃN BAN ĐẦU ---")
        X_l, y_l, X_u, _ = simulate_unlabeled_data(X_train, y_train, label_percent=pct)
        
        # 1. Đội Baseline 
        sup_model = clone(base_model)
        sup_model.fit(X_l, y_l)
        y_pred_sup = sup_model.predict(X_test)
        f1_sup = f1_score(y_test, y_pred_sup, average='weighted', zero_division=0)
        
        # 2. Đội Đột phá (Self-Training)
        semi_model = self_training_loop(X_l, y_l, X_u, base_model, confidence_threshold=0.8)
        y_pred_semi = semi_model.predict(X_test)
        f1_semi = f1_score(y_test, y_pred_semi, average='weighted', zero_division=0)
        
        print(f"   => F1-Score Baseline: {f1_sup*100:.2f}% | F1-Score Self-Training: {f1_semi*100:.2f}%")
        
        results.append({
            'percent': pct,
            'supervised_f1': f1_sup,
            'semi_supervised_f1': f1_semi
        })
        
    print("\n-> [Semi-Supervised] HOÀN TẤT THỰC NGHIỆM!")
    return pd.DataFrame(results)

# ==============================================================================
# VŨ KHÍ BỔ SUNG: VÁ LỖ HỔNG IMPORTERROR & ĐẠT CHUẨN TIÊU CHÍ F
# ==============================================================================
def plot_learning_curve(results_df, title="Learning Curve", save_path=None):
    """
    [Tiêu chí F] Vẽ đường cong học tập chứng minh sự vượt trội của Self-Training.
    """
    plt.figure(figsize=(10, 5), dpi=100)
    
    x_percent = results_df['percent'] * 100
    
    # Vẽ 2 đường đua nhau
    plt.plot(x_percent, results_df['supervised_f1'] * 100, marker='o', color='red', linestyle='--', linewidth=2.5, label='Chỉ dùng nhãn có sẵn (Supervised)')
    plt.plot(x_percent, results_df['semi_supervised_f1'] * 100, marker='s', color='green', linewidth=2.5, label='Kích hoạt Tự học (Self-Training)')
    
    plt.title(title, fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Tỷ lệ dữ liệu có nhãn (%)", fontsize=12)
    plt.ylabel("Điểm F1-Score (%)", fontsize=12)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.show()