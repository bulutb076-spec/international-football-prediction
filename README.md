# ⚽ Yapay Sinir Ağları ile Uluslararası Futbol Maçı Tahmini

Bu proje, 1872'den günümüze kadar oynanan uluslararası futbol maçlarının verilerini kullanarak, maç sonuçlarını tahmin eden bir **Derin Öğrenme (Deep Learning)** modelidir. Model; ev sahibi galibiyeti, deplasman galibiyeti ve beraberlik olmak üzere 3 farklı senaryoyu tahmin etmek üzere eğitilmiştir.

## 🌟 Projenin Amacı ve Özellikleri

* **Veri Ön İşleme (Data Preprocessing):** Takım isimleri `LabelEncoder` kullanılarak sayısal ID'lere dönüştürülmüş ve modelin anlayabileceği formata getirilmiştir.
* **Yapay Sinir Ağı (ANN):** TensorFlow ve Keras kullanılarak, birbirine bağlı gizli katmanlardan (Hidden Layers) oluşan ardışık (Sequential) bir model kurulmuştur.
* **Çoklu Sınıflandırma (Multiclass Classification):** Çıkış katmanında `softmax` aktivasyon fonksiyonu kullanılarak maç sonucunun 3 farklı ihtimali (1: Ev Sahibi, 2: Deplasman, 0: Beraberlik) yüzdelik olasılıklarla hesaplanmıştır.
* **Görselleştirme:** Matplotlib kullanılarak modelin eğitim sürecindeki öğrenme eğrisi (Accuracy) görselleştirilmiştir.

## 🛠️ Kullanılan Teknolojiler

* **Dil:** Python
* **Veri İşleme:** Pandas, NumPy
* **Makine Öğrenmesi (Ön İşleme):** Scikit-Learn
* **Derin Öğrenme Modeli:** TensorFlow, Keras
* **Veri Görselleştirme:** Matplotlib
* **Veri Seti Kaynağı:** Kaggle (`martj42/international-football-results-from-1872-to-2017`)

## 🚀 Kurulum ve Çalıştırma

Projeyi kendi bilgisayarınızda çalıştırmak için aşağıdaki adımları izleyebilirsiniz:

1. Projeyi bilgisayarınıza klonlayın:
   ```bash
   git clone [https://github.com/bulutb076-spec/international-football-prediction.git](https://github.com/bulutb076-spec/international-football-prediction.git)
   cd international-football-prediction
