import streamlit as st
import pandas as pd
import plotly.express as px
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

#######################################
# PAGE SETUP
#######################################
st.set_page_config(
    page_title="💰 AI Product Profitability & Pricing Advisor",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.title("💰 AI Product Profitability & Pricing Advisor")
st.caption("Analisis HPP, Margin Laba & Strategi Harga UMKM berbasis Akuntansi Biaya + Gemini AI")

#######################################
# LOAD API (Gemini)
#######################################
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if GEMINI_API_KEY:
    client = genai.Client(api_key=GEMINI_API_KEY)
else:
    client = None

MODEL_ID = "gemini-3.5-flash-lite"

#######################################
# FUNGSI ANALISIS PROFITABILITAS (RULE-BASED)
#######################################
def analyze_profitability(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    
    # Perhitungan Akuntansi Biaya Dasar
    data["Total_Biaya_Unit"] = data["HPP_Modal"] + data["Biaya_Tambahan"]
    data["Laba_Unit"] = data["Harga_Jual"] - data["Total_Biaya_Unit"]
    data["Margin_Persen"] = (data["Laba_Unit"] / data["Harga_Jual"]) * 100
    data["Total_Omzet"] = data["Harga_Jual"] * data["Qty_Terjual"]
    data["Total_Laba"] = data["Laba_Unit"] * data["Qty_Terjual"]

    # Batas rata-rata untuk klasifikasi 4 Kuadran (Menu Engineering)
    avg_qty = data["Qty_Terjual"].mean()
    avg_margin = data["Margin_Persen"].mean()

    def classify(row):
        if row["Laba_Unit"] <= 0:
            return "❌ Rugi (Stop / Revisi Harga)"
        elif row["Qty_Terjual"] >= avg_qty and row["Margin_Persen"] >= avg_margin:
            return "🌟 Bintang (Laris & Untung Besar)"
        elif row["Qty_Terjual"] >= avg_qty and row["Margin_Persen"] < avg_margin:
            return "🐴 Kuda Beban (Laris, Margin Tipis)"
        elif row["Qty_Terjual"] < avg_qty and row["Margin_Persen"] >= avg_margin:
            return "🧩 Potensial (Kurang Laris, Margin Besar)"
        else:
            return "⚠️ Beban (Kurang Laris & Margin Tipis)"

    data["Kategori_Produk"] = data.apply(classify, axis=1)
    return data.sort_values(by="Total_Laba", ascending=False)

#######################################
# FUNGSI AI COMMENTARY (GEMINI)
#######################################
def generate_pricing_advice(analyzed_df: pd.DataFrame) -> str:
    if not client:
        return "⚠️ AI Commentary tidak aktif (GEMINI_API_KEY belum diatur)."

    summary_cols = ["Nama_Produk", "Qty_Terjual", "Harga_Jual", "Total_Biaya_Unit", "Laba_Unit", "Margin_Persen", "Total_Laba", "Kategori_Produk"]
    text_summary = analyzed_df[summary_cols].to_string(index=False)

    prompt = f"""
    Anda adalah Konsultan Akuntansi Biaya & Strategi Bisnis UMKM. Analisis data profitabilitas produk berikut:
    {text_summary}

    Berikan analisis praktis dalam bahasa Indonesia meliputi:
    1. **Evaluasi Kesehatan Margin**: Produk mana yang menyumbang laba terbesar dan mana yang diam-diam menggerus keuntungan/rugi.
    2. **Strategi Penyesuaian Harga & HPP**: Rekomendasi kenaikan harga atau efisiensi biaya untuk produk kategori 'Kuda Beban' atau 'Rugi'.
    3. **Strategi Bundling / Promosi**: Cara menggabungkan produk 'Bintang' dengan produk 'Potensial' agar penjualan naik.
    """
    try:
        response = client.models.generate_content(
            model=MODEL_ID,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.5)
        )
        return response.text
    except Exception as e:
        return f"❌ Error AI Commentary: {e}"

#######################################
# DATA UPLOAD & DASHBOARD
#######################################
uploaded_file = st.file_uploader("📂 Upload Data Penjualan & HPP Produk (Excel/CSV)", type=["xlsx", "xls", "csv"])

if uploaded_file:
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    required_cols = {"Nama_Produk", "Qty_Terjual", "Harga_Jual", "HPP_Modal", "Biaya_Tambahan"}
    if required_cols.issubset(df.columns):
        # Simpan hasil ke session_state agar hemat API saat chat
        if "last_file" not in st.session_state or st.session_state.last_file != uploaded_file.name:
            st.session_state.last_file = uploaded_file.name
            st.session_state.analyzed_df = analyze_profitability(df)
            st.session_state.ai_advice = generate_pricing_advice(st.session_state.analyzed_df)
            st.session_state.chat_history = [
                {"role": "assistant", "content": st.session_state.ai_advice}
            ]

        res_df = st.session_state.analyzed_df

        # Ringkasan KPI
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Omzet", f"Rp {res_df['Total_Omzet'].sum():,.0f}")
        col2.metric("Total Laba Bersih", f"Rp {res_df['Total_Laba'].sum():,.0f}")
        avg_m = (res_df["Total_Laba"].sum() / res_df["Total_Omzet"].sum()) * 100
        col3.metric("Rata-rata Margin Bersih", f"{avg_m:.1f}%")

        # Grafik 4 Kuadran (Scatter Plot)
        st.subheader("🎯 Matriks Profitabilitas Produk (Kuantitas vs Margin %)")
        fig = px.scatter(
            res_df,
            x="Qty_Terjual",
            y="Margin_Persen",
            size="Total_Omzet",
            color="Kategori_Produk",
            hover_name="Nama_Produk",
            text="Nama_Produk",
            labels={"Qty_Terjual": "Jumlah Terjual (Unit)", "Margin_Persen": "Margin Laba Bersih (%)"}
        )
        fig.update_traces(textposition="top center")
        st.plotly_chart(fig, use_container_width=True)

        # Tabel Hasil Perhitungan
        st.subheader("📋 Rincian Perhitungan HPP & Margin per Produk")
        st.dataframe(res_df, use_container_width=True)

        # Rekomendasi Gemini AI
        st.subheader("🤖 Rekomendasi Konsultan AI (Gemini)")
        st.markdown(st.session_state.ai_advice)

        # Chat Mode Simulasi Harga
        st.subheader("💬 Simulasi Harga & Tanya Jawab AI")
        for msg in st.session_state.chat_history:
            st.chat_message(msg["role"]).write(msg["content"])

        if question := st.chat_input("Contoh: Jika harga produk terlaris dinaikkan 10%, berapa tambahan labanya?"):
            st.session_state.chat_history.append({"role": "user", "content": question})
            st.chat_message("user").write(question)

            if client:
                try:
                    gemini_contents = [
                        types.Content(
                            role="model" if m["role"] == "assistant" else "user",
                            parts=[types.Part.from_text(text=m["content"])]
                        )
                        for m in st.session_state.chat_history
                    ]
                    response = client.models.generate_content(
                        model=MODEL_ID,
                        contents=gemini_contents,
                        config=types.GenerateContentConfig(
                            system_instruction=f"Anda adalah Konsultan Akuntansi Biaya UMKM. Data produk:\n{res_df.to_string(index=False)}",
                            temperature=0.5
                        )
                    )
                    answer = response.text
                    st.session_state.chat_history.append({"role": "assistant", "content": answer})
                    st.chat_message("assistant").write(answer)
                except Exception as e:
                    st.error(f"❌ Error chat: {e}")
    else:
        st.warning(f"⚠️ File harus memiliki kolom: {', '.join(required_cols)}")
else:
    st.info("⬆️ Upload file Excel/CSV dengan kolom: Nama_Produk, Qty_Terjual, Harga_Jual, HPP_Modal, Biaya_Tambahan.")
