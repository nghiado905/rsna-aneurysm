import pandas as pd

class AneurysmMetadata:
    """Class truy vấn 18 trường metadata từ train.csv theo SeriesInstanceUID"""
    
    def __init__(self, csv_path):
        """Khởi tạo với đường dẫn train.csv"""
        self.train = pd.read_csv(csv_path)
        self.fields = [
            'SeriesInstanceUID', 'PatientAge', 'PatientSex', 'Modality',
            'Left Infraclinoid Internal Carotid Artery', 'Right Infraclinoid Internal Carotid Artery',
            'Left Supraclinoid Internal Carotid Artery', 'Right Supraclinoid Internal Carotid Artery',
            'Left Middle Cerebral Artery', 'Right Middle Cerebral Artery', 
            'Anterior Communicating Artery', 'Left Anterior Cerebral Artery', 
            'Right Anterior Cerebral Artery', 'Left Posterior Communicating Artery', 
            'Right Posterior Communicating Artery', 'Basilar Tip', 'Other Posterior Circulation', 
            'Aneurysm Present'
        ]
        print(f"✅ Loaded {len(self.train)} rows | {self.train['SeriesInstanceUID'].nunique()} series")
    
    def get(self, series_id):
        """Truy vấn metadata theo series_id → RETURN DICT"""
        result = self.train[self.train['SeriesInstanceUID'] == series_id]
        if len(result) > 0:
            return result.iloc[0][self.fields].to_dict()
        return None
    
    def get_formatted(self, series_id):
        """Truy vấn + format đẹp → RETURN STRING"""
        info = self.get(series_id)
        if info is None:
            return f"❌ Không tìm thấy: {series_id}"
        
        output = f"""
{'='*80}
📋 METADATA: {series_id[:30]}...
{'='*80}
Patient:     {info['PatientAge']} tuổi, {info['PatientSex']}
Modality:    {info['Modality']}

🧠 ANEURYSM: {info['Aneurysm Present']}

📍 LOCATIONS:
"""
        locations = []
        loc_fields = self.fields[4:-1]  # 16 location fields
        for field in loc_fields:
            if info[field] == 1:
                short_name = field.replace(' Internal Carotid Artery', ' ICA').replace(' Cerebral Artery', ' CA')
                locations.append(f"  • {short_name}")
        
        if locations:
            output += "\n".join(locations)
        else:
            output += "  • None"
        
        return output
    
    def find_aneurysm(self, limit=5):
        """Tìm N series có aneurysm"""
        aneurysm_series = self.train[self.train['Aneurysm Present'] == 1]['SeriesInstanceUID'].head(limit)
        results = []
        for sid in aneurysm_series:
            info = self.get(sid)
            locs = [f for f in self.fields[4:-1] if info[f] == 1]
            results.append({
                'series_id': sid[:30] + "...",
                'age': info['PatientAge'],
                'sex': info['PatientSex'],
                'locations': ", ".join(locs[-3:]) if len(locs) > 3 else ", ".join(locs)
            })
        return pd.DataFrame(results)
    
    def search_by_age(self, age_min=30, age_max=60):
        """Tìm series theo độ tuổi"""
        age_filtered = self.train[(self.train['PatientAge'].astype(float) >= age_min) & 
                                  (self.train['PatientAge'].astype(float) <= age_max)]
        return age_filtered['SeriesInstanceUID'].tolist()

# --- SỬ DỤNG CLASS ---
# if __name__ == "__main__":
    # KHỞI TẠO
    
    # # 1. TRUY VẤN 1 ID
    # series_id = "1.2.826.0.1.3680043.8.498.10004044428023505108375152878107656647"
    # print(meta.get_formatted(series_id))
    
    # # 2. TRUY VẤN NHANH (DICT)
    # info = meta.get(series_id)
    # print(f"\nQuick: Age={info['PatientAge']}, Aneurysm={info['Aneurysm Present']}")
    
    # # 3. TÌM 5 ANEURYSM
    # print("\n🧠 TOP 5 ANEURYSM SERIES:")
    # print(meta.find_aneurysm(5))
    
    # # 4. TÌM THEO TUỔI
    # print(f"\n🎯 SERIES 30-60 tuổi: {len(meta.search_by_age(30, 60))} series")