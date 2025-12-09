import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

# =========================================================
# BƯỚC 1 — ĐỌC DATASET
# =========================================================
df = pd.read_csv("student_exam_dataset/student_exam_scores.csv")
print("\n=== Dataset (Full) ===")
print(df)


# =========================================================
# BƯỚC 2 — RỜI RẠC HÓA DỮ LIỆU (DISCRETIZATION)
# =========================================================
def discretize_binning(df):
    result = pd.DataFrame()
    
    # 1. Hours Studied: Dùng qcut (chia đều số lượng người vào 3 nhóm)
    # Vì dữ liệu giờ học có thể bị trùng nhiều, cần thêm duplicates='drop' hoặc dùng rank
    # Ở đây ta dùng cut cho an toàn nếu dữ liệu rời rạc quá ít giá trị unique
    result["STUDIED_HOURS"] = pd.qcut(df["hours_studied"].rank(method='first'), q=3, labels=["LOW", "MEDIUM", "HIGH"])

    # 2. Sleep Hours: Dùng cut (giữ nguyên ý nghĩa y học tốt hơn qcut)
    # Nhưng nếu muốn test binning thuần túy:
    result["SLEEP"] = pd.qcut(df["sleep_hours"], q=3, labels=["LOW", "NORMAL", "HIGH"])

    # 3. Attendance: Dùng qcut
    result["ATTENDANCE"] = pd.qcut(df["attendance_percent"], q=3, labels=["LOW", "MEDIUM", "HIGH"])

    # 4. Previous Scores: Dùng qcut
    result["PREV_SCORE"] = pd.qcut(df["previous_scores"], q=3, labels=["POOR", "AVERAGE", "GOOD"])

    # 5. Exam Score: Dùng qcut
    result["EXAM_SCORE"] = pd.qcut(df["exam_score"], q=3, labels=["POOR", "AVERAGE", "GOOD"])
    
    # Chuyển đổi sang One-Hot Encoding (Apriori cần dạng 0/1)
    # Hàm get_dummies sẽ tự tách cột EXAM_SCORE thành EXAM_SCORE_POOR, EXAM_SCORE_GOOD...
    result = pd.get_dummies(result)
    
    # Đổi True/False thành 1/0
    result = result.astype(int)
    
    return result


transactions = discretize_binning(df)
print("\n=== Transactions (binary) ===")
print(transactions)


# =========================================================
# BƯỚC 3 — THIẾT LẬP THAM SỐ APRIORI
# =========================================================
min_sup = 0.20       # 20%
min_conf = 0.60      # 60%
num_trans = len(transactions)
min_sup_count = int(min_sup * num_trans)

print("\n=== Apriori Parameters ===")
print("min_sup:", min_sup)
print("min_conf:", min_conf)
print("Total transactions:", num_trans)
print("min_sup_count:", min_sup_count)


# =========================================================
# BƯỚC 4 — CHẠY APRIORI (THƯ VIỆN MLXTEND)
# =========================================================
transactions_bool = transactions.astype(bool)
frequent_itemsets = apriori(transactions_bool,
                            min_support=min_sup,
                            use_colnames=True,
                            verbose=1)

frequent_itemsets["support_count"] = frequent_itemsets["support"] * num_trans

print("\n=== Cac tap pho bien (Frequent Itemsets) (all Lk) ===")
print(frequent_itemsets)

# =========================================================
# BƯỚC 5 — IN THÔNG TIN C1, C2, C3… (DẠNG NHÓM)
# =========================================================
print("\n=== CÁC TẬP PHỔ BIẾN THEO CẤP (L1, L2, L3...) ===")
frequent_itemsets["itemset_size"] = frequent_itemsets["itemsets"].apply(lambda x: len(x))

for k in sorted(frequent_itemsets["itemset_size"].unique()):
    print(f"\n--- L{k} (tập phổ biến {k} phần tử) ---")
    print(frequent_itemsets[frequent_itemsets["itemset_size"] == k][["itemsets", "support", "support_count"]])



# =========================================================
# BƯỚC 6 — PHÁT HIỆN CÁC LUẬT KẾT HỢP MẠNH
# =========================================================
rules = association_rules(frequent_itemsets,
                          metric="confidence",
                          min_threshold=min_conf)

# Tính thêm lift theo định nghĩa chuẩn
rules = rules[["antecedents", "consequents", "support",
               "confidence", "lift"]]

print("\n=== Strong Association Rules (confidence ≥ min_conf) ===")
print(rules)



# Công thức tính support:
# support(A) = P(A) = count(A) / total_transactions

# Công thức tính confidence:
# confidence(A -> B) = P(B | A) = P(A ∩ B) / P(A)
# confidence(A -> B) = support(A ∩ B) / support(A)

# Công thức tính lift:
# lift(A -> B) = P(A ∩ B) / (P(A) * P(B))
# lift(A -> B) = support(A ∩ B) / (support(A) * support(B))
# lift(A -> B) = Confidence(A⇒ B) / support(B))
