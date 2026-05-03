# --- 1. GEREKLİ KÜTÜPHANELER ---
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import kagglehub

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


# --- 2. VERİ SETİNİ İNDİRME VE OKUMA ---
# Veri setini indir ve klasör yolunu al
path = kagglehub.dataset_download("martj42/international-football-results-from-1872-to-2017")
print("Verilerin indiği klasör:", path)

# Klasör yolu ile dosya adını birleştir ve ana maç verisini oku
csv_yolu = os.path.join(path, 'results.csv')
mac_sonuc = pd.read_csv(csv_yolu)

print("Veri setindeki kolonlar:\n", mac_sonuc.columns)


# --- 3. VERİ ÖN İŞLEME (PREPROCESSING) ---
# if/elif/else mantığının Pandasçası:
kosullar = [
    (mac_sonuc['home_score'] > mac_sonuc['away_score']),  # Ev sahibi yendiyse (1)
    (mac_sonuc['home_score'] < mac_sonuc['away_score']),  # Deplasman yendiyse (2)
    (mac_sonuc['home_score'] == mac_sonuc['away_score'])  # Beraberlikse (0)
]
degerler = [1, 2, 0]

# 'score' adında yeni hedef kolonumuzu (label) oluşturuyoruz
mac_sonuc['score'] = np.select(kosullar, degerler)

# LabelEncoder'ı çağıralım
le = LabelEncoder()

# Bütün takımların isimlerini tek bir listede (havuzda) toplayıp eğitelim
# Böylece her takımın evrensel tek bir ID'si olacak
tum_takimlar = pd.concat([mac_sonuc['home_team'], mac_sonuc['away_team']])
le.fit(tum_takimlar)

# İsimleri ID'lere çevirip yeni kolonlara yazalım
mac_sonuc['home_team_id'] = le.transform(mac_sonuc['home_team'])
mac_sonuc['away_team_id'] = le.transform(mac_sonuc['away_team'])

# neutral (tarafsız saha) kolonunu 1 ve 0'a çeviriyoruz
mac_sonuc['neutral'] = mac_sonuc['neutral'].astype(int)

# date (tarih) kolonunu okuyup içinden sadece yılı çekiyoruz
mac_sonuc['year'] = pd.to_datetime(mac_sonuc['date']).dt.year

# Artık işimize yaramayan metin kolonlarını, tarih ve skorları TEK SEFERDE siliyoruz
silinecek_kolonlar = [
    'home_team', 'away_team', 'tournament', 'city', 'country', 
    'date', 'home_score', 'away_score'
]
mac_sonuc = mac_sonuc.drop(columns=silinecek_kolonlar)


# --- 4. EĞİTİM VE TEST VERİSİ AYRIMI ---
X = mac_sonuc.drop('score', axis=1)
y = mac_sonuc['score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)


# --- 5. YAPAY SİNİR AĞI (DEEP LEARNING) MODELİ KURULUMU ---
# Modelimizi katmanları arka arkaya ekleyeceğimiz "Sequential" (Ardışık) yapıda başlatıyoruz
model = Sequential()

# 1. GİZLİ KATMAN (Hidden Layer)
# 32: Bu katmandaki nöron (düğüm) sayısı. Başlangıç için idealdir.
# activation='relu': Nöronların öğrenmesini sağlayan standart matematiksel fonksiyon.
# input_shape: Modele kaç tane girdi vereceğimizi söylüyoruz (X_train'in sütun sayısı)
model.add(Dense(32, activation='relu', input_shape=(X_train.shape[1],)))

# 2. GİZLİ KATMAN
# Ağı biraz daha derinleştirmek için 16 nöronluk bir katman daha ekliyoruz
model.add(Dense(16, activation='relu'))

# ÇIKIŞ KATMANI (Output Layer)
# 3: Çünkü 3 tane ihtimalimiz var (0: Beraberlik, 1: Ev Sahibi, 2: Deplasman)
# activation='softmax': Çok sınıflı sınıflandırmalarda sonuçları yüzde (%) olasılığa çeviren fonksiyondur.
model.add(Dense(3, activation='softmax'))

# Modeli derliyoruz (Nasıl öğreneceğini söylüyoruz)
model.compile(optimizer='adam', 
              loss='sparse_categorical_crossentropy', 
              metrics=['accuracy'])

# Modelin özetini ekrana yazdırıyoruz
model.summary()


# --- 6. MODELİ EĞİTME ---
# epochs=50: Tüm veri setinin üzerinden 50 kere geç (50 tur çalış)
# batch_size=32: Verileri 32'şerli paketler halinde alarak öğren (daha hızlı ve dengeli olur)
# validation_split=0.2: Eğitim yaparken bir yandan da verinin %20'sini ayırıp kendini test et
history = model.fit(
    X_train, y_train, 
    epochs=50, 
    batch_size=32, 
    validation_split=0.2
)


# --- 7. MODEL BAŞARISINI ÖLÇME ---
# Modeli hiç görmediği test verisi ile sınava sokuyoruz
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"\nModelin GERÇEK Başarı Oranı (Test Accuracy): %{test_acc * 100:.2f}")


# --- 8. SONUÇLARI GÖRSELLEŞTİRME ---
# Eğitim ve Doğrulama başarılarının grafiği (GitHub'da şık durması için boyut ve ızgara eklendi)
plt.figure(figsize=(10, 6))
plt.plot(history.history['accuracy'], label='Eğitim Başarısı (Train)', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Doğrulama Başarısı (Validation)', linewidth=2)
plt.title('Yapay Sinir Ağı - Öğrenme Eğrisi', fontsize=14)
plt.ylabel('Başarı Oranı (Accuracy)', fontsize=12)
plt.xlabel('Tur (Epoch)', fontsize=12)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7) # Arkaya şeffaf bir ızgara koyar, okunmayı kolaylaştırır
plt.show()