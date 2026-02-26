import os
import json
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

def generate_project_summary(metrics_dir):
    """
    [Tổng tư lệnh Báo cáo] Thu thập toàn bộ kết quả từ các Giai đoạn trước.
    Quét thư mục outputs/metrics/ để gộp các file JSON và CSV lại thành một báo cáo duy nhất.
    """
    print(f"-> [MLOps] Đang quét kho lưu trữ kết quả: {metrics_dir} ...")
    
    summary = {
        "supervised": None,
        "semi_supervised": None,
        "time_series_smape": None,
        "time_series_details": None
    }

    # =====================================================================
    # 1. THU THẬP KẾT QUẢ SUPERVISED (BƯỚC 4A)
    # =====================================================================
    sup_path = os.path.join(metrics_dir, "supervised_metrics.json")
    if os.path.exists(sup_path):
        with open(sup_path, 'r', encoding='utf-8') as f:
            summary["supervised"] = json.load(f)
        print("   [+] Đã thu thập thành công bảng điểm Học Có Giám Sát (JSON).")
    else:
        print("   [-] CẢNH BÁO: Không tìm thấy supervised_metrics.json")

    # =====================================================================
    # 2. THU THẬP KẾT QUẢ SEMI-SUPERVISED (BƯỚC 4B)
    # =====================================================================
    semi_path = os.path.join(metrics_dir, "semi_supervised_results.csv")
    if os.path.exists(semi_path):
        semi_df = pd.read_csv(semi_path)
        summary["semi_supervised"] = semi_df
        print("   [+] Đã thu thập thành công dữ liệu thực nghiệm Học Bán Giám Sát (CSV).")
    else:
        print("   [-] CẢNH BÁO: Không tìm thấy semi_supervised_results.csv")

    # =====================================================================
    # 3. THU THẬP KẾT QUẢ TIME-SERIES ETS (BƯỚC 5)
    # =====================================================================
    ts_path = os.path.join(metrics_dir, "time_series_results.csv")
    if os.path.exists(ts_path):
        ts_df = pd.read_csv(ts_path)
        summary["time_series_details"] = ts_df
        
        # Tự động trích xuất cột sMAPE (Dự phòng các trường hợp đặt tên cột khác nhau)
        smape_col = 'Sai_số_sMAPE(%)' if 'Sai_số_sMAPE(%)' in ts_df.columns else 'Sai_số_sMAPE (%)'
        
        if smape_col in ts_df.columns:
            avg_smape = ts_df[smape_col].mean()
            summary["time_series_smape"] = round(avg_smape, 2)
            print(f"   [+] Đã thu thập thành công Chuỗi thời gian. (Sai số sMAPE toàn hệ thống: {summary['time_series_smape']}%)")
        else:
            print("   [-] CẢNH BÁO: Không tìm thấy cột sMAPE trong file time_series_results.csv")
    else:
        print("   [-] CẢNH BÁO: Không tìm thấy time_series_results.csv")

    print("\n-> [Thành công] Đã đóng gói toàn bộ dữ liệu. Sẵn sàng kết xuất Báo cáo cuối cùng!")
    return summary