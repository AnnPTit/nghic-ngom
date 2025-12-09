# ================================================================
# Import thư viện
# ================================================================
import pandas as pd
import os
from mlxtend.frequent_patterns import apriori, association_rules

# ================================================================
# 1. Đọc dữ liệu
# ================================================================
df = pd.read_csv("student_exam_dataset/student_exam_scores.csv")
print(df)

# ================================================================
# 2.Tiền xử lý: rời rạc hóa các cột số
# ================================================================
df["hours_studied_bin"] = pd.cut(df["hours_studied"], bins=[0,3,6,10], labels=["ít", "trung bình", "nhiều"])
df["sleep_hours_bin"] = pd.cut(df["sleep_hours"], bins=[0,6,8,10], labels=["ít", "trung bình", "nhiều"])
df["attendance_bin"] = pd.cut(df["attendance_percent"], bins=[50,70,85,100], labels=["thấp", "trung bình", "cao"], include_lowest=True)
df["previous_score_bin"] = pd.cut(df["previous_scores"], bins=[40,60,80,95], labels=["thấp", "trung bình", "cao"], include_lowest=True)
df["exam_score_bin"] = pd.cut(df["exam_score"], bins=[17,25,35,52], labels=["thấp", "trung bình", "cao"], include_lowest=True)

# Kiểm tra lại phân bố
for col in ["hours_studied_bin", "sleep_hours_bin", "attendance_bin", "previous_score_bin", "exam_score_bin"]:
    print(f"\n{col}:\n", df[col].value_counts())

# Giữ lại các cột rời rạc
df_discrete = df[["hours_studied_bin","sleep_hours_bin","attendance_bin","previous_score_bin","exam_score_bin"]]

# ================================================================
# 3️.Mã hóa One-Hot Encoding
# ================================================================
df_encoded = pd.get_dummies(df_discrete)

# ================================================================
# 4️.Áp dụng giải thuật Apriori
# ================================================================
frequent_itemsets = apriori(df_encoded, min_support=0.15, use_colnames=True)
frequent_itemsets.sort_values("support", ascending=False, inplace=True)

print("\n Các tập phổ biến (frequent itemsets):")
print(frequent_itemsets.head(200))

# ================================================================
# 5️.Sinh luật kết hợp
# ================================================================
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.6)
rules = rules.sort_values(["lift", "confidence"], ascending=[False, False])

# ================================================================
# 6️.Xuất kết quả ra file CSV
# ================================================================
output_dir = "student_exam_dataset/output"
os.makedirs(output_dir, exist_ok=True)

# ================================================================
# 🔹 1. Xuất danh sách tập phổ biến (Frequent Itemsets)
# ================================================================
frequent_itemsets_sorted = frequent_itemsets.sort_values(by="support", ascending=False)
desc_frequent = [
    "# Các cột:",
    "# itemsets = tập hợp các mục xuất hiện cùng nhau trong dữ liệu",
    "# support = tần suất xuất hiện của tập mục (phổ biến bao nhiêu trong toàn bộ dữ liệu)",
    ""
]
with open(os.path.join(output_dir, "frequent_itemsets.csv"), "w", encoding="utf-8-sig") as f:
    f.write("\n".join(desc_frequent))
    frequent_itemsets_sorted.to_csv(f, index=False)

# ================================================================
# 🔹 2. In & xuất: Các luật kết hợp mạnh nhất
# ================================================================
print("\n Các luật kết hợp mạnh nhất:")
top_rules = rules[["antecedents", "consequents", "support", "confidence", "lift"]].head(200)
print(top_rules)

desc_rules = [
    "# Các cột:",
    "# antecedents = vế trái của luật (điều kiện)",
    "# consequents = vế phải của luật (kết quả)",
    "# support = độ phổ biến (tần suất xuất hiện trong dữ liệu)",
    "# confidence = độ tin cậy (xác suất luật đúng)",
    "# lift = độ nâng (mức cải thiện so với ngẫu nhiên)",
    ""
]
with open(os.path.join(output_dir, "association_rules_top.csv"), "w", encoding="utf-8-sig") as f:
    f.write("\n".join(desc_rules))
    top_rules.to_csv(f, index=False)

# ================================================================
# 🔹 3. In & xuất: Các luật thể hiện mối quan hệ giữa hành vi học tập và điểm số
# ================================================================
print("\n Các luật thể hiện mối quan hệ giữa hành vi học tập và điểm số:")
exam_related_rows = []  # danh sách để lưu dữ liệu cho CSV

for _, row in rules.iterrows():
    left = ', '.join(list(row['antecedents']))
    right = ', '.join(list(row['consequents']))
    if any(x in right for x in ['previous_score_bin', 'exam_score_bin']):
        line = f"- {left}  →  {right} (conf={row['confidence']:.2f}, lift={row['lift']:.2f})"
        print(line)
        exam_related_rows.append({
            "antecedents": left,
            "consequents": right,
            "support": row["support"],
            "confidence": row["confidence"],
            "lift": row["lift"]
        })

exam_related_df = pd.DataFrame(exam_related_rows)
with open(os.path.join(output_dir, "exam_related_rules.csv"), "w", encoding="utf-8-sig") as f:
    f.write("\n".join(desc_rules))
    exam_related_df.to_csv(f, index=False)

# ================================================================
#  Thông báo hoàn tất
# ================================================================
print("\n Đã xuất các kết quả ra thư mục:")
print(f"- Các tập phổ biến → {os.path.join(output_dir, 'frequent_itemsets.csv')}")
print(f"- Các luật mạnh nhất → {os.path.join(output_dir, 'association_rules_top.csv')}")
print(f"- Các luật liên quan điểm số → {os.path.join(output_dir, 'exam_related_rules.csv')}")
