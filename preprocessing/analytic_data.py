import pandas as pd
import os

# Read data
df = pd.read_csv(r'D:\VietRAD\rsna-intracranial-aneurysm-detection\train.csv')

# Location columns
location_cols = [
    'Left Infraclinoid Internal Carotid Artery',
    'Right Infraclinoid Internal Carotid Artery',
    'Left Supraclinoid Internal Carotid Artery',
    'Right Supraclinoid Internal Carotid Artery',
    'Left Middle Cerebral Artery',
    'Right Middle Cerebral Artery',
    'Anterior Communicating Artery',
    'Left Anterior Cerebral Artery',
    'Right Anterior Cerebral Artery',
    'Left Posterior Communicating Artery',
    'Right Posterior Communicating Artery',
    'Basilar Tip',
    'Other Posterior Circulation'
]

# 🔥 FOLDER 1: SPLIT DATA BY LOCATION (KEEP ALL COLUMNS)
folder1_path = r'D:\VietRAD\rsna-intracranial-aneurysm-detection\FOLDER_1_DATA'
os.makedirs(folder1_path, exist_ok=True)

print("📁 FOLDER 1: SPLIT DATA BY DISEASE LOCATION AND NO DISEASE")
print("="*70)

# 1. NO DISEASE PATIENTS (KEEP ALL 4 COLUMNS)
df_no_disease = df[df[location_cols].sum(axis=1) == 0][['SeriesInstanceUID', 'PatientAge', 'PatientSex', 'Modality']]
no_file = os.path.join(folder1_path, 'NO_DISEASE.csv')
df_no_disease.to_csv(no_file, index=False, encoding='utf-8-sig')
print(f"✅ NO_DISEASE.csv: {len(df_no_disease)} patients")

# 2. BY EACH DISEASE LOCATION (KEEP ALL 4 COLUMNS)
for location in location_cols:
    df_location = df[df[location] == 1][['SeriesInstanceUID', 'PatientAge', 'PatientSex', 'Modality']]
    filename = f'{location.replace(" ", "_").replace(",", "")}.csv'
    file_path = os.path.join(folder1_path, filename)
    df_location.to_csv(file_path, index=False, encoding='utf-8-sig')
    print(f"✅ {filename}: {len(df_location)} patients")

print(f"\n🎉 FOLDER 1 COMPLETED!")
print(f"📁 Path: {folder1_path}")
print(f"📄 Total: {1 + len(location_cols)} = {14} CSV files")

# 🔥 FOLDER 2: PATIENT COUNT STATISTICS (ONLY "WITH DISEASE")
folder2_path = r'D:\VietRAD\rsna-intracranial-aneurysm-detection\FOLDER_2_STATS'
os.makedirs(folder2_path, exist_ok=True)

print("\n📁 FOLDER 2: PATIENT COUNT STATISTICS (ONLY WITH DISEASE)")
print("="*70)

# Tổng số bệnh nhân (gốc)
total_patients = len(df)

# Danh sách thống kê
stats_data = []

# 1️⃣ Nhóm không bệnh
no_file = os.path.join(folder1_path, 'NO_DISEASE.csv')
df_no = pd.read_csv(no_file)
no_count = len(df_no)
stats_data.append({
    'LOCATION': 'NO_DISEASE',
    'PATIENTS_WITH_DISEASE': no_count
})

# 2️⃣ Thống kê từng vị trí bệnh
for location in location_cols:
    filename = f'{location.replace(" ", "_").replace(",", "")}.csv'
    file_path = os.path.join(folder1_path, filename)
    
    if os.path.exists(file_path):
        df_loc = pd.read_csv(file_path)
        count_with = len(df_loc)
        stats_data.append({
            'LOCATION': location,
            'PATIENTS_WITH_DISEASE': count_with
        })

# 3️⃣ Tạo DataFrame và lưu ra file CSV
stats_df = pd.DataFrame(stats_data)
stats_file = os.path.join(folder2_path, 'PATIENT_COUNTS_SUMMARY.csv')
stats_df.to_csv(stats_file, index=False, encoding='utf-8-sig')

# 4️⃣ In ra bảng thống kê gọn
print("\n📊 PATIENT COUNT BY LOCATION:")
print("Location".ljust(45) + "WITH_DISEASE".rjust(15))
print("-" * 60)

# Sắp xếp theo số bệnh nhân giảm dần
sorted_stats = stats_df.sort_values('PATIENTS_WITH_DISEASE', ascending=False)

for _, row in sorted_stats.iterrows():
    print(f"{row['LOCATION']:<45} {row['PATIENTS_WITH_DISEASE']:>14}")

print(f"\n💾 SAVED: {stats_file}")
print(f"🎉 FOLDER 2 COMPLETED — ONLY COUNT BY DISEASE LOCATION!")

import pandas as pd
import os

# ===== PATH =====
base_path = r'D:\VietRAD\rsna-intracranial-aneurysm-detection'
csv_file = os.path.join(base_path, 'train.csv')
folder1_path = os.path.join(base_path, 'FOLDER_1_DATA')
folder2_path = os.path.join(base_path, 'FOLDER_2_STATS')

# ===== READ ORIGINAL DATA =====
df = pd.read_csv(csv_file)

location_cols = [
    'Left Infraclinoid Internal Carotid Artery',
    'Right Infraclinoid Internal Carotid Artery',
    'Left Supraclinoid Internal Carotid Artery',
    'Right Supraclinoid Internal Carotid Artery',
    'Left Middle Cerebral Artery',
    'Right Middle Cerebral Artery',
    'Anterior Communicating Artery',
    'Left Anterior Cerebral Artery',
    'Right Anterior Cerebral Artery',
    'Left Posterior Communicating Artery',
    'Right Posterior Communicating Artery',
    'Basilar Tip',
    'Other Posterior Circulation'
]

print("\n🔎 VERIFYING ORIGINAL FILE STATISTICS")
print("=" * 70)

# 1️⃣ Tổng số bệnh nhân trong file gốc
total_patients = len(df)
print(f"📄 Total patients in train.csv: {total_patients}")

# 2️⃣ Đếm trực tiếp từ file gốc
counts_from_original = {}
for location in location_cols:
    counts_from_original[location] = int(df[location].sum())
counts_from_original["NO_DISEASE"] = int((df[location_cols].sum(axis=1) == 0).sum())

# 3️⃣ Đọc lại thống kê từ file đã xuất
stats_file = os.path.join(folder2_path, 'PATIENT_COUNTS_SUMMARY.csv')
df_stats = pd.read_csv(stats_file)
counts_from_folder = dict(zip(df_stats['LOCATION'], df_stats['PATIENTS_WITH_DISEASE']))

# 4️⃣ So sánh từng vị trí
print("\n📊 COMPARISON BETWEEN ORIGINAL CSV AND GENERATED FILES:")
print("Location".ljust(45) + "ORIGINAL".rjust(12) + "GENERATED".rjust(12) + "MATCH?".rjust(10))
print("-" * 80)

for loc, orig_count in counts_from_original.items():
    gen_count = counts_from_folder.get(loc, 0)
    match = "✅" if orig_count == gen_count else "❌"
    print(f"{loc:<45} {orig_count:>11} {gen_count:>11} {match:>9}")

# 5️⃣ Kết luận tổng
mismatched = [loc for loc in counts_from_original if counts_from_original[loc] != counts_from_folder.get(loc, 0)]
if len(mismatched) == 0:
    print("\n🎉 ALL COUNTS MATCH PERFECTLY! FOLDER_1 & FOLDER_2 DATA ARE CORRECT ✅")
else:
    print("\n⚠️ MISMATCH FOUND in the following locations:")
    for loc in mismatched:
        print(f" - {loc}: Original={counts_from_original[loc]}, Generated={counts_from_folder.get(loc, 0)}")
