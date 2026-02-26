import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

def prepare_data_for_apriori(df):
    """
    [Tiền xử lý riêng cho Apriori] - Đã bọc lót CHỐNG TRÀN RAM
    Chỉ định đích danh danh sách các cột hành vi để tránh "Nổ tổ hợp" hàng tỷ phép tính.
    """
    print("   [+] Đang ép kiểu dữ liệu và LỌC ĐẶC TRƯNG chuẩn bị cho Apriori...")
    
    # BỘ LỌC ĐẶC TRƯNG (Vũ khí chống sập RAM): 
    # Thay vì lấy bừa mọi thứ, ta chỉ lấy các hành vi thực sự có ý nghĩa
    whitelist = [
        'absences_bin', 'studytime_bin', 'failures_bin', 
        'G1_mat_bin', 'G2_mat_bin',
        'internet', 'romantic', 'goout', 'freetime', 'schoolsup'
    ]
    
    # Chỉ lấy những cột thực sự tồn tại trong dataset
    selected_cols = [c for c in whitelist if c in df.columns]
    df_selected = df[selected_cols].copy()
    
    # Xử lý riêng biến Target (is_pass) để nhãn in ra có chữ Đỗ/Trượt
    if 'is_pass' in df.columns:
        df_selected['Kết_quả'] = df['is_pass'].map({1: 'Đỗ', 0: 'Trượt'})

    # Biến đổi One-Hot Encoding (Ép kiểu boolean cho thuật toán mlxtend bản mới)
    df_encoded = pd.get_dummies(df_selected).astype(bool)
    
    print(f"   [+] Đã thu gọn One-Hot: Chỉ còn ma trận {df_encoded.shape[1]} cột Bool an toàn.")
    return df_encoded

def mine_association_rules(df, min_support=0.1, min_confidence=0.6):
    """Chạy thuật toán Apriori tìm luật kết hợp"""
    print("-> [Apriori] Đang khởi động máy quét tìm Luật kết hợp...")
    
    # Bước 1: Lấy dữ liệu đã lọc (không còn bị 382 cột nữa)
    df_encoded = prepare_data_for_apriori(df)
    
    # Bước 2: Tìm tập phổ biến (Low Memory Mode được kích hoạt ngầm khi số lượng cột ít)
    print(f"   [+] Đang quét tập phổ biến với min_support = {min_support}...")
    frequent_itemsets = apriori(df_encoded, min_support=min_support, use_colnames=True)
    
    if frequent_itemsets.empty:
        print("⚠️ [Cảnh báo] Không tìm thấy tập phổ biến nào. Hãy thử giảm min_support xuống!")
        return pd.DataFrame()
    
    # Bước 3: Sinh luật
    print(f"   [+] Đang sinh luật với min_confidence = {min_confidence}...")
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
    
    if rules.empty:
        print("⚠️ [Cảnh báo] Không sinh được luật nào. Hãy thử giảm min_confidence!")
        return pd.DataFrame()
    
    # Bước 4: Lọc luật mục tiêu (Chỉ lấy luật nhắm tới kết quả Đỗ/Trượt)
    target_rules = rules[
        rules['consequents'].apply(lambda x: 'Kết_quả_Đỗ' in str(x) or 'Kết_quả_Trượt' in str(x))
    ]
    
    if not target_rules.empty:
        rules = target_rules
    
    rules = rules.sort_values(by=['confidence', 'lift'], ascending=[False, False])
    
    print(f"-> [Apriori] TÌM THẤY {len(rules)} LUẬT KẾT HỢP CÓ GIÁ TRỊ!")
    return rules

def format_rules_for_printing(rules_df, top_n=5):
    """Dịch luật máy tính sang tiếng người để in ra báo cáo"""
    if rules_df.empty:
        return []
    
    formatted_rules = []
    for idx, row in rules_df.head(top_n).iterrows():
        antecedents = ", ".join(list(row['antecedents']))
        consequents = ", ".join(list(row['consequents']))
        
        rule_str = f"NẾU [{antecedents}] \n   => THÌ [{consequents}]"
        stats_str = f"   (Độ tin cậy: {row['confidence']*100:.1f}% | Support: {row['support']*100:.1f}% | Lift: {row['lift']:.2f})"
        
        formatted_rules.append(f"{rule_str}\n{stats_str}\n")
        
    return formatted_rules