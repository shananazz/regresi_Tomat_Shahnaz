import pandas as pd
import joblib
import streamlit as st

st.sidebar.title ("Machine Learning")
st.sidebar.success ("Dibuat oleh Shahnaz Adelia Putri")

st.title("Regresi penjualan Tomat")
st.markdown("Aplikasi mechine learning regression untuk menghitung total penjualan tomat berdasarkan fitur harga, Hari, Cuaca, dan Promo")

model_forest = joblib.load("model_forest.joblib")

Harga = st.slider ("Harga", 0, 20000, 7000)
Hari = st.selectbox ("Hari",["Senin","Selasa","Rabu","Kamis","Jumat","Sabtu","Minggu"])
Cuaca = st.selectbox("Cuaca",["Cerah","Hujan","Berawan"])
Promo = st.pills("Promo", ["Ya","Tidak"], default="Tidak")

if st.button("Prediki"):
    data_baru = pd.DataFrame([[Harga,Hari,Cuaca,Promo]],
    columns=["Harga","Hari","Cuaca","Promo"])
    prediksi = model_forest.predict(data_baru)[0]
    print(f"Model memprediksi total penjualannya{prediksi:.0f}")
    st.balloons()
