import pandas as pd
import matplotlib.pyplot as plt
import os

# ===== PATH =====
base_path = r'D:\VietRAD\rsna-intracranial-aneurysm-detection'
csv_file = os.path.join(base_path, 'train.csv')
stats_file = os.path.join(base_path, 'FOLDER_2_STATS', 'PATIENT_COUNTS_SUMMARY.csv')
plot_folder = os.path.join(base_path, 'FOLDER_2_STATS', 'plots')

os.makedirs(plot_folder, exist_ok=True)

# ===== READ DATA =====
df = pd.read_csv(csv_file)
df_stats = pd.read_csv(stats_file)

# ===== LOCATION COLUMNS =====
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

# ==========================================================
# 📊 1. BIỂU ĐỒ TỔNG SỐ LƯỢNG BỆNH NHÂN THEO VỊ TRÍ
# ==========================================================
df_disease = df_stats[df_stats['LOCATION'] != 'NO_DISEASE'].sort_values('PATIENTS_WITH_DISEASE', ascending=True)

plt.figure(figsize=(12, 6))
plt.barh(df_disease['LOCATION'], df_disease['PATIENTS_WITH_DISEASE'], color='#3B82F6')
plt.xlabel('Số bệnh nhân bị phình (people)')
plt.ylabel('Vị trí mạch máu')
plt.title('📊 Thống kê số bệnh nhân bị phình theo từng vị trí mạch máu')
plt.tight_layout()
plt.savefig(os.path.join(plot_folder, 'patients_by_location.png'), dpi=300)
plt.close()

# ==========================================================
# 🥧 2. BIỂU ĐỒ TRÒN TỶ LỆ GIỮA CÁC VỊ TRÍ
# ==========================================================
plt.figure(figsize=(8, 8))
plt.pie(
    df_disease['PATIENTS_WITH_DISEASE'],
    labels=df_disease['LOCATION'],
    autopct='%1.1f%%',
    startangle=90,
)
plt.title('🥧 Tỷ lệ phình theo từng vị trí mạch máu (không tính NO_DISEASE)')
plt.tight_layout()
plt.savefig(os.path.join(plot_folder, 'pie_disease_distribution.png'), dpi=300)
plt.close()

# ==========================================================
# 🔍 3. BIỂU ĐỒ SO SÁNH GIỮA BỆNH VÀ KHÔNG BỆNH
# ==========================================================
num_no = int(df_stats[df_stats['LOCATION'] == 'NO_DISEASE']['PATIENTS_WITH_DISEASE'])
num_yes = int(df_disease['PATIENTS_WITH_DISEASE'].sum())

plt.figure(figsize=(6, 6))
plt.bar(['Không bị phình', 'Bị phình'], [num_no, num_yes], color=['#4CAF50', '#EF4444'])
plt.ylabel('Số bệnh nhân')
plt.title('🔍 So sánh giữa bệnh nhân có và không có phình mạch')
for i, v in enumerate([num_no, num_yes]):
    plt.text(i, v + 50, f"{v:,}", ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(plot_folder, 'compare_no_vs_yes.png'), dpi=300)
plt.close()

# ==========================================================
# 👶 4. PHÂN TÍCH ĐỘ TUỔI MẮC THEO TỪNG VỊ TRÍ
# ==========================================================
# Lọc các cột tuổi hợp lệ
df['PatientAge'] = pd.to_numeric(df['PatientAge'], errors='coerce')
df_age = df[['PatientAge'] + location_cols].dropna(subset=['PatientAge'])

for location in location_cols:
    df_loc = df_age[df_age[location] == 1]

    if len(df_loc) > 0:
        plt.figure(figsize=(8, 5))
        plt.hist(df_loc['PatientAge'], bins=20, color='#F59E0B', edgecolor='black')
        plt.title(f'📈 Phân bố độ tuổi bệnh nhân bị phình tại\n{location}')
        plt.xlabel('Tuổi')
        plt.ylabel('Số bệnh nhân')
        plt.tight_layout()

        # Lưu ảnh
        safe_name = location.replace(' ', '_').replace(',', '')
        plt.savefig(os.path.join(plot_folder, f'age_distribution_{safe_name}.png'), dpi=300)
        plt.close()

print(f"\n🎉 Tất cả biểu đồ đã được tạo và lưu tại: {plot_folder}")
print("📄 Bao gồm:")
print(" - patients_by_location.png")
print(" - pie_disease_distribution.png")
print(" - compare_no_vs_yes.png")
print(" - age_distribution_<vị trí>.png (13 file)")
print("\n✅ Phân tích hoàn tất!")
