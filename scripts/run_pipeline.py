import os
import sys

# ==============================================================================
# BỘ ĐỊNH VỊ TỌA ĐỘ (CHỐNG LỖI MODULENOTFOUNDERROR)
# Ép Python nhận diện thư mục gốc (BLT_DATA) làm độ ưu tiên số 1
# ==============================================================================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))

if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Bắt đầu import các thư viện và module sau khi đã định vị xong
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import warnings

warnings.filterwarnings("ignore")

from src.models.supervised import prepare_training_data, run_supervised_experiment
from src.models.semi_supervised import run_semi_supervised_experiment
from src.models.advanced_time_series import run_time_series_experiment
from src.evaluation.report import generate_project_summary

def print_header(title):
    print("\n" + "★"*70)
    print(f"🚀 {title}")
    print("★"*70)

def main():
    print_header("KHỞI ĐỘNG HỆ THỐNG HUẤN LUYỆN LÕI (PURE PYTHON PIPELINE)")
    
    # 1. NẠP DỮ LIỆU ĐÃ CLEAN
    data_path = os.path.join(project_root, "outputs", "data", "cleaned_student_data.csv")
    metrics_dir = os.path.join(project_root, "outputs", "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    
    if not os.path.exists(data_path):
        print(f"[-] LỖI CHÍ MẠNG: Không tìm thấy dữ liệu tại {data_path}")
        print("[-] Tư lệnh vui lòng chạy Notebook 01_eda.ipynb để tạo dữ liệu trước!")
        sys.exit(1)

    print("[+] Đang nạp bộ dữ liệu sinh viên chuẩn hóa...")
    df_clean = pd.read_csv(data_path)
    X_encoded, y = prepare_training_data(df_clean, target_col='is_pass')
    
    # Chia tập dữ liệu chung cho cả Supervised và Semi
    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42, stratify=y)
    
    # ---------------------------------------------------------
    print_header("BƯỚC 1: KÍCH HOẠT LÕI CÓ GIÁM SÁT (SUPERVISED LEARNING)")
    print("[+] Đang cho 4 thuật toán (Logistic, Tree, RF, XGB) chạy đua PR-AUC...")
    sup_results, _ = run_supervised_experiment(X_train, X_test, y_train, y_test)
    print("   -> Hoàn tất! Đã lưu sổ điểm vào outputs/metrics/")

    # ---------------------------------------------------------
    print_header("BƯỚC 2: KÍCH HOẠT LÕI TỰ HỌC (SEMI-SUPERVISED)")
    print("[+] Giả lập kịch bản khuyết thiếu nhãn (10% - 50%) và Tự học...")
    base_rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight='balanced')
    semi_results = run_semi_supervised_experiment(X_train, y_train, X_test, y_test, base_model=base_rf)
    semi_path = os.path.join(metrics_dir, "semi_supervised_results.csv")
    semi_results.to_csv(semi_path, index=False)
    print(f"   -> Hoàn tất! Đã bóc phốt nhãn giả và lưu tại: {semi_path}")

    # ---------------------------------------------------------
    print_header("BƯỚC 3: KÍCH HOẠT LÕI DỰ BÁO TƯƠNG LAI (TIME-SERIES ETS)")
    print("[+] Đang quét đà học tập của toàn bộ sinh viên...")
    tong_so_sv = len(df_clean)
    ts_results, _ = run_time_series_experiment(df_clean, sample_size=tong_so_sv)
    ts_path = os.path.join(metrics_dir, "time_series_results.csv")
    ts_results.to_csv(ts_path, index=False)
    print(f"   -> Hoàn tất! Sai số sMAPE đã được ghi nhận tại: {ts_path}")

    # ---------------------------------------------------------
    print_header("BƯỚC 4: TỔNG HỢP BÁO CÁO TOÀN HỆ THỐNG")
    print("[+] Đang triệu hồi Thư ký MLOps tổng hợp dữ liệu...")
    summary = generate_project_summary(metrics_dir)
    
    if summary:
        print("\n🏆 TÓM TẮT THÀNH TÍCH MÔ HÌNH (QUICK SUMMARY):")
        if 'supervised' in summary and summary['supervised']:
            pr_auc = summary['supervised'][0].get('pr_auc', 0)
            print(f"   - PR-AUC Phân lớp tốt nhất : {pr_auc*100:.2f}%")
            
        if 'semi_supervised' in summary:
            best_semi = summary['semi_supervised']['semi_supervised_f1'].iloc[-1]
            print(f"   - F1-Score Tự học cao nhất : {best_semi*100:.2f}%")
            
        # --- VÁ LỖI Ở ĐÂY: Kiểm tra kỹ xem smape có bị None không ---
        if 'time_series_smape' in summary and summary['time_series_smape'] is not None:
            smape = summary['time_series_smape']
            print(f"   - Sai số Dự báo Time-Series: {smape:.2f}%")
        else:
            # Nếu Thư ký MLOps không tìm thấy cột, ta báo đã lưu thành công là được!
            print("   - Sai số Dự báo Time-Series: Đã lưu chi tiết trong time_series_results.csv")

if __name__ == "__main__":
    main()