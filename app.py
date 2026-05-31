import streamlit as st
import pandas as pd
import joblib


try:
    model = joblib.load('svm_model.pkl')
    scaler = joblib.load('scaler.pkl')
    lda = joblib.load('lda.pkl')
    le = joblib.load('label_encoder.pkl')
except FileNotFoundError:
    st.error("Model dosyaları bulunamadı. Lütfen önce Jupyter'deki kaydetme kodunu çalıştırın.")


st.title(" İnsan Aktivitesi Tanıma (HAR) Uygulaması")
st.markdown("Bu uygulama, akıllı telefon sensör verilerini kullanarak kişinin hangi aktiviteyi yaptığını (%98.4 SVM Doğruluğu ile) tahmin eder.")


uploaded_file = st.file_uploader("Lütfen tahmin edilecek sensör verilerini içeren bir CSV dosyası yükleyin", type="csv")

if uploaded_file is not None:
   
    input_data = pd.read_csv(uploaded_file, sep=";")
    
    st.subheader("Yüklenen Veri Önizlemesi:")
    st.dataframe(input_data.head())

    if st.button("Aktiviteleri Tahmin Et"):
        with st.spinner("Sensör verileri analiz ediliyor..."):
            
            if 'Activity' in input_data.columns:
                features = input_data.drop('Activity', axis=1)
            else:
                features = input_data.copy()

            try:
                
                scaled_data = scaler.transform(features)
                
                
                lda_data = lda.transform(scaled_data)
                
                
                predictions_encoded = model.predict(lda_data)
                
                
                predictions = le.inverse_transform(predictions_encoded)
                
                
                input_data['Tahmin Edilen Aktivite'] = predictions
                st.success("Tahmin işlemi başarıyla tamamlandı!")
                
                st.subheader("Sonuçlar:")
                
                cols_to_show = list(input_data.columns[:5]) + ['Tahmin Edilen Aktivite']
                st.dataframe(input_data[cols_to_show])
            except Exception as e:
                st.error(f"Tahmin sırasında bir hata oluştu. Veri setinizin sütunlarının eğitim verisiyle aynı olduğundan emin olun. Hata: {e}")