import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix

# Thiết lập style chung cho toàn bộ biểu đồ dự án để báo cáo có tính đồng nhất
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    'figure.max_open_warning': 0, # Chống lỗi tràn RAM cảnh báo
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12
})

def _save_or_show(save_path):
    """Hàm ẩn hỗ trợ MLOps: Tự động lưu ảnh nét VÀ HIỂN THỊ LUÔN TRÊN NOTEBOOK"""
    if save_path:
        try:
            folder = os.path.dirname(save_path)
            if folder:
                os.makedirs(folder, exist_ok=True)
            # 1. Lưu ảnh vào thư mục để dành báo cáo (chuẩn nét 300 dpi)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"-> [Plots] Đã xuất biểu đồ chuẩn HD tại: {save_path}")
            
            # 2. HIỂN THỊ TRỰC TIẾP CHO BẠN XEM TRÊN JUPYTER
            plt.show() 
            
        except Exception as e:
            print(f"⚠️ [LỖI Vẽ Hình] Không thể lưu biểu đồ tại {save_path}: {e}")
        finally:
            # 3. Dọn dẹp RAM triệt để
            plt.clf()
            plt.close('all')
    else:
        plt.show()

# ==========================================
# 1. BIỂU ĐỒ KHÁM PHÁ DỮ LIỆU (EDA - NỘI DUNG B)
# ==========================================
def plot_grade_distribution(df, title="Phân phối điểm cuối kỳ", save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    sns.histplot(df['G3_mat'], bins=20, kde=True, color='#3498db', ax=axes[0])
    axes[0].set_title('Điểm Toán (G3_mat)')
    axes[0].set_xlabel('Điểm số (0-20)')
    
    sns.histplot(df['G3_por'], bins=20, kde=True, color='#e67e22', ax=axes[1])
    axes[1].set_title('Điểm Bồ Đào Nha (G3_por)')
    axes[1].set_xlabel('Điểm số (0-20)')
    
    _save_or_show(save_path)

def plot_social_impact(df, title="Tác động hành vi đến điểm số", save_path=None):
    potential_bases = ['internet', 'studytime', 'romantic', 'goout']
    behavior_cols = []
    
    for base in potential_bases:
        if base in df.columns:
            behavior_cols.append(base)
        elif f"{base}_mat" in df.columns:
            behavior_cols.append(f"{base}_mat")
            
    if not behavior_cols:
        return

    n_cols = len(behavior_cols)
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
    
    if n_cols == 1:
        axes = [axes]
    
    for i, col in enumerate(behavior_cols):
        # Nâng cấp: Dùng hue=col để tránh warning của Seaborn bản mới
        sns.boxplot(x=col, y='G3_mat', data=df, hue=col, palette='Set2', legend=False, ax=axes[i])
        display_name = col.replace('_mat', '').replace('_por', '').capitalize()
        axes[i].set_title(f'{display_name} vs Điểm Toán (G3)')
        axes[i].set_ylabel('Điểm G3 Toán' if i == 0 else '')
        
    _save_or_show(save_path)

def plot_correlation_heatmap(df, title="Ma trận tương quan đa biến", save_path=None):
    plt.figure(figsize=(14, 10))
    corr = df.select_dtypes(include=[np.number]).corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=False, cmap='coolwarm', center=0, fmt=".2f", linewidths=0.5)
    plt.title(title, fontsize=16, pad=20)
    _save_or_show(save_path)

# ==========================================
# 2. BIỂU ĐỒ KIỂM CHỨNG TIỀN XỬ LÝ (PREPROCESSING)
# ==========================================
def plot_class_balance(df, target_col='is_pass', title="Tỷ lệ Đỗ / Trượt (Class Balance)", save_path=None):
    if target_col not in df.columns:
        return
    plt.figure(figsize=(6, 6))
    counts = df[target_col].value_counts()
    labels = ['Đỗ (1)' if idx == 1 else 'Trượt (0)' for idx in counts.index]
    
    plt.pie(counts, labels=labels, autopct='%1.1f%%', startangle=90, 
            colors=['#2ecc71', '#e74c3c'], explode=[0.05]*len(counts), shadow=True)
    plt.title(title, fontsize=14, pad=20)
    _save_or_show(save_path)

def plot_binned_distributions(df, binned_cols, title="Phân phối dữ liệu sau Rời rạc hóa", save_path=None):
    valid_cols = [col for col in binned_cols if col in df.columns]
    if not valid_cols:
        return
    
    n_cols = len(valid_cols)
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
    if n_cols == 1: axes = [axes]
    
    for i, col in enumerate(valid_cols):
        # Nâng cấp: Thêm hue=col và legend=False để code chạy êm ru không báo warning vàng
        sns.countplot(x=col, data=df, hue=col, palette='Set3', legend=False, ax=axes[i])
        clean_name = col.replace('_bin', '').replace('_mat', '').capitalize()
        axes[i].set_title(f'Phân phối {clean_name}')
        axes[i].set_ylabel('Số lượng SV' if i == 0 else '')
        axes[i].set_xlabel('Nhóm (Category)')
        axes[i].tick_params(axis='x', rotation=45)
        
    plt.tight_layout()
    _save_or_show(save_path)

# ==========================================
# 3. BIỂU ĐỒ PHÂN CỤM (MINING - NỘI DUNG C)
# ==========================================
def plot_elbow_method(distortions, K_range, title="Phương pháp Elbow chọn K tối ưu", save_path=None):
    plt.figure(figsize=(8, 5))
    plt.plot(K_range, distortions, 'bx-', color='#2c3e50', linewidth=2, markersize=8)
    plt.xlabel('Số lượng cụm (k)')
    plt.ylabel('Inertia (Biến dạng nội cụm)')
    plt.title(title)
    plt.grid(True, linestyle='--', alpha=0.5)
    _save_or_show(save_path)

# ==========================================
# 4. BIỂU ĐỒ ĐÁNH GIÁ MÔ HÌNH SUPERVISED (NỘI DUNG G)
# ==========================================
def plot_confusion_matrix(y_true, y_pred, title="Ma trận nhầm lẫn (Confusion Matrix)", save_path=None):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Trượt (0)', 'Đỗ (1)'], 
                yticklabels=['Trượt (0)', 'Đỗ (1)'])
    plt.xlabel('Dự báo của AI (Predicted)')
    plt.ylabel('Thực tế (Actual)')
    plt.title(title)
    _save_or_show(save_path)

def plot_feature_importance(model, feature_names, title="Độ quan trọng của đặc trưng", top_n=10, save_path=None):
    if not hasattr(model, 'feature_importances_'):
        print("⚠️ [Cảnh báo] Mô hình này không hỗ trợ Feature Importance.")
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n] 
    
    plt.figure(figsize=(10, 6))
    # Nâng cấp: Thêm hue để tránh warning
    sns.barplot(x=importances[indices], y=np.array(feature_names)[indices], hue=np.array(feature_names)[indices], palette='viridis', legend=False)
    plt.title(title)
    plt.xlabel('Mức độ đóng góp (Importance Score)')
    _save_or_show(save_path)

# ==========================================
# 5. BIỂU ĐỒ SEMI-SUPERVISED (NỘI DUNG F)
# ==========================================
def plot_learning_curve(results_df, title="Đường cong học tập: Supervised vs Semi-supervised", save_path=None):
    plt.figure(figsize=(10, 6))
    plt.plot(results_df['percent'] * 100, results_df['supervised_f1'], 'o-', label='Supervised Baseline', color='#e74c3c', linewidth=2)
    plt.plot(results_df['percent'] * 100, results_df['semi_supervised_f1'], 's--', label='Semi-supervised (Self-Training)', color='#2ecc71', linewidth=2)
    plt.title(title)
    plt.xlabel('Tỷ lệ dữ liệu có nhãn ban đầu (%)')
    plt.ylabel('F1-Score (Càng cao càng tốt)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc='lower right')
    _save_or_show(save_path)

# ==========================================
# 6. BIỂU ĐỒ TIME-SERIES ETS
# ==========================================
def plot_time_series_forecast(history, actual_g3, pred_g3, student_id, title="Dự báo chuỗi thời gian mô hình ETS", save_path=None):
    plt.figure(figsize=(10, 5))
    weeks = np.arange(1, len(history) + 1)
    
    plt.plot(weeks, history, marker='o', linestyle='-', label=f'SV {student_id}: Lịch sử học', color='#3498db')
    
    next_week = len(history) + 1
    plt.plot(next_week, pred_g3, marker='X', markersize=12, color='#e74c3c', label='Dự báo ETS')
    plt.plot([weeks[-1], next_week], [history[-1], pred_g3], linestyle='--', color='#e74c3c')
    
    plt.plot(next_week, actual_g3, marker='*', markersize=14, color='#2ecc71', label='Thực tế G3')
    
    plt.title(title)
    plt.xlabel('Thời gian (Tuần học giả lập)')
    plt.ylabel('Điểm số (0-20)')
    plt.xticks(np.arange(1, next_week + 1), [f'Tuần {i}' for i in range(1, next_week)] + ['Tuần 11 (G3)'])
    plt.ylim(0, 21)
    plt.legend(loc='lower left')
    _save_or_show(save_path)