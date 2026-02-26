import pandas as pd
import numpy as np
from src.data.loader import load_config

def engineer_features(df):
    """
    [Lõi MLOps] Kỹ thuật Đặc trưng (Feature Engineering):
    1. Tạo nhãn phân loại Đỗ/Trượt (is_pass) dựa trên ngưỡng điểm chuẩn.
    2. Rời rạc hóa (Binning) các biến liên tục thành Categorical để chạy thuật toán Apriori.
    """
    print("-> [Feature Builder] Đang nhào nặn đặc trưng và tạo nhãn...")
    df_eng = df.copy()
    
    # Tự động kéo thông số cấu hình (Ngưỡng điểm, các mốc cắt Bin) từ params.yaml
    config = load_config()

    # ==========================================
    # 1. TẠO NHÃN DỰ BÁO (TARGET LABEL)
    # ==========================================
    threshold = config['data_prep']['pass_threshold']
    
    # Chúng ta ưu tiên dự báo điểm Toán (G3_mat)
    if 'G3_mat' in df_eng.columns:
        # Nếu điểm >= 10 -> 1 (Đỗ), ngược lại -> 0 (Trượt)
        df_eng['is_pass'] = (df_eng['G3_mat'] >= threshold).astype(int)
        pass_rate = df_eng['is_pass'].mean() * 100
        print(f"   [+] Đã tạo nhãn 'is_pass' (Ngưỡng >= {threshold}). Tỷ lệ đỗ: {pass_rate:.1f}%")
    else:
        print("⚠️ [Cảnh báo] Không tìm thấy cột G3_mat để tạo nhãn.")

    # ==========================================
    # 2. RỜI RẠC HÓA HÀNH VI (BINNING CHO APRIORI)
    # ==========================================
    features_cfg = config['features']

    # Hàm ẩn hỗ trợ cắt Bin an toàn, chống văng lỗi nếu cột không tồn tại
    def apply_binning(col_name, bins_key, labels_key, new_col_name):
        if col_name in df_eng.columns:
            df_eng[new_col_name] = pd.cut(
                df_eng[col_name], 
                bins=features_cfg[bins_key], 
                labels=features_cfg[labels_key]
            )
            print(f"   [+] Đã rời rạc hóa '{col_name}' thành '{new_col_name}'")

    # Áp dụng cắt Bin cho 3 biến hành vi cốt lõi (Theo đúng cấu hình params.yaml)
    apply_binning('absences_mat', 'absences_bins', 'absences_labels', 'absences_bin')
    apply_binning('studytime_mat', 'studytime_bins', 'studytime_labels', 'studytime_bin')
    apply_binning('failures_mat', 'failures_bins', 'failures_labels', 'failures_bin')

    # ==========================================
    # 3. [VŨ KHÍ BÍ MẬT] RỜI RẠC HÓA PHONG ĐỘ HỌC TẬP
    # ==========================================
    # Để Apriori tìm được luật xịn (VD: G1 kém + Vắng nhiều -> Trượt), 
    # ta phải biến điểm G1, G2 thành chữ (kem, trung_binh, kha_gioi).
    grade_bins = [-1, 9, 13, 20]
    grade_labels = ['kem', 'trung_binh', 'kha_gioi'] 
    
    for g_col in ['G1_mat', 'G2_mat']:
        if g_col in df_eng.columns:
            df_eng[f'{g_col}_bin'] = pd.cut(df_eng[g_col], bins=grade_bins, labels=grade_labels)
            print(f"   [+] Đã phân loại phong độ '{g_col}' thành '{g_col}_bin'")

    print(f"-> [Feature Builder] Hoàn tất! Tổng số lượng đặc trưng: {df_eng.shape[1]}")
    return df_eng