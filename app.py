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
st.caption("Analisis HPP, Margin Laba & Strategi Harga Retail berbasis Akuntansi Biaya + Gemini AI")

#######################################
# LOAD API (Gemini)
#######################################
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if GEMINI_API_KEY:
    client = genai.Client(api_key=GEMINI_API_KEY)
else:
    client = None

MODEL_ID = "gemini-3.5-flash-lite"  # Menggunakan model Gemini terbaru yang stabil

#######################################
# FUNGSI AGREGASI & ANALISIS PROFITABILITAS
#######################################
def analyze_profitability(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    
    # Hitung biaya tambahan per transaksi (pengiriman + platform + packing)
    data["biaya_tambahan_trx"] = (
        data["biaya_pengiriman"] + data["biaya_platform"] + data["biaya_packing"]
    )

    # Agregasi dari level transaksi (55k rows) ke level produk
    agg_df = data.groupby(["nama_produk", "kategori", "brand"], as_index=False).agg(
        Qty_Terjual=("qty", "sum"),
        Rata2_Harga_List=("harga_list", "mean"),
        Rata2_Diskon_Persen=("diskon_persen", "mean"),
        Total_Omzet=("total_penjualan", "sum"),
        Total_HPP_Modal=("biaya_produksi", "sum"),
        Total_Biaya_Tambahan=("biaya_tambahan_trx", "sum"),
        Total_Biaya=("total_biaya", "sum"),
        Total_Laba=("profit", "sum")
    )

    # Perhitungan Metrik Rata-rata per Unit & Margin
    agg_df["Harga_Jual_Nett_Unit"] = agg_df["Total_Omzet"] / agg_df["Qty_Terjual"]
    agg_df["HPP_Modal_Unit"] = agg_df["Total_HPP_Modal"] / agg_df["Qty_Terjual"]
    agg_df["Biaya_Tambahan_Unit"] = agg_df["Total_Biaya_Tambahan"] / agg_df["Qty_Terjual"]
    agg_df["Total_Biaya_Unit"] = agg_df["Total_Biaya"] / agg_df["Qty_Terjual"]
    agg_df["Laba_Unit"] = agg_df["Total_Laba"] / agg_df["Qty_Terjual"]
    agg_df["Margin_Persen"] = (agg_df["Total_Laba"] / agg_df["Total_Omzet"]) * 100

    # Batas rata-rata untuk klasifikasi 4 Kuadran (Menu Engineering)
    avg_qty = agg_df["Qty_Terjual"].mean()
    avg_margin = agg_df["Margin_Persen"].mean()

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

    agg_df["Kategori_Produk"] = agg_df.apply(classify, axis=1)
    return agg_df.sort_values(by="Total_Laba", ascending=False)

#######################################
# FUNGSI AI COMMENTARY (GEMINI)
#######################################
def generate_pricing_advice(analyzed_df: pd.DataFrame) -> str:
    if not client:
        return "⚠️ AI Commentary tidak aktif (GEMINI_API_KEY belum diatur)."

    summary_cols = [
        "nama_produk", "kategori", "Qty_Terjual", "Rata2_Diskon_Persen",
        "Harga_Jual_Nett_Unit", "HPP_Modal_Unit", "Biaya_Tambahan_Unit",
        "Laba_Unit", "Margin_Persen", "Total_Laba", "Kategori_Produk"
    ]
    text_summary = analyzed_df[summary_cols].round(2).to_string(index=False)

    prompt = f"""
    Anda adalah Konsultan Akuntansi Biaya & Strategi Bisnis Retail/UMKM. Analisis data profitabilitas produk hasil agregasi berikut:
    {text_summary}

    Catatan konteks data:
    - Harga_Jual_Nett_Unit sudah memperhitungkan potongan diskon (Rata2_Diskon_Persen).
    - Biaya_Tambahan_Unit mencakup biaya pengiriman, biaya admin platform (Tokopedia/Shopee), dan biaya packing.

    Berikan analisis praktis dalam bahasa Indonesia meliputi:
    1. **Evaluasi Kesehatan Margin & Dampak Biaya Platform/Diskon**: Produk mana yang menyumbang laba terbesar dan produk mana yang marginnya tergerus oleh diskon atau biaya tambahan (ongkir/platform/packing).
    2. **Strategi Penyesuaian Harga & Efisiensi Biaya**: Rekomendasi kenaikan harga, pengaturan batas diskon maksimal, atau efisiensi biaya untuk produk kategori 'Kuda Beban' atau 'Beban'.
    3. **Strategi Bundling / Promosi**: Cara menggabungkan produk 'Bintang' dengan produk 'Potensial' agar perputaran stok meningkat tanpa mengorbankan margin.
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
uploaded_file = st.file_uploader("📂 Upload Data Transaksi Retail (CSV/Excel)", type=["xlsx", "xls", "csv"])

if uploaded_file:
    # Cache pembacaan file agar cepat untuk 55.000 baris
    @st.cache_data
    def load_data(file):
        if file.name.endswith(".csv"):
            return pd.read_csv(file)
        return pd.read_excel(file)

    df = load_data(uploaded_file)

    required_cols = {
        "nama_produk", "kategori", "brand", "qty", "harga_list", "harga_jual",
        "diskon_persen", "total_penjualan", "biaya_produksi", "biaya_pengiriman",
        "biaya_platform", "biaya_packing", "total_biaya", "profit"
    }

    if required_cols.issubset(df.columns):
        # Sidebar Filter untuk eksplorasi per Channel atau Kategori
        st.sidebar.header("🔍 Filter Analisis")
        
        if "channel_penjualan" in df.columns:
            channels = ["Semua Channel"] + sorted(df["channel_penjualan"].dropna().unique().tolist())
            selected_channel = st.sidebar.selectbox("Channel Penjualan", channels)
            if selected_channel != "Semua Channel":
                df = df[df["channel_penjualan"] == selected_channel]
        else:
            selected_channel = "Semua Channel"

        categories = ["Semua Kategori"] + sorted(df["kategori"].dropna().unique().tolist())
        selected_category = st.sidebar.selectbox("Kategori Produk", categories)
        if selected_category != "Semua Kategori":
            df = df[df["kategori"] == selected_category]

        # Kunci state berdasarkan kombinasi nama file + filter aktif
        state_key = f"{uploaded_file.name}_{selected_channel}_{selected_category}"

        if "last_state_key" not in st.session_state or st.session_state.last_state_key != state_key:
            st.session_state.last_state_key = state_key
            st.session_state.analyzed_df = analyze_profitability(df)
            st.session_state.ai_advice = generate_pricing_advice(st.session_state.analyzed_df)
            st.session_state.chat_history = [
                {"role": "assistant", "content": st.session_state.ai_advice}
            ]

        res_df = st.session_state.analyzed_df

        # Ringkasan KPI
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Transaksi", f"{len(df):,} Order")
        col2.metric("Total Omzet", f"Rp {res_df['Total_Omzet'].sum():,.0f}")
        col3.metric("Total Laba Bersih", f"Rp {res_df['Total_Laba'].sum():,.0f}")
        avg_m = (res_df["Total_Laba"].sum() / res_df["Total_Omzet"].sum()) * 100
        col4.metric("Rata-rata Margin Bersih", f"{avg_m:.1f}%")

        # Grafik 4 Kuadran (Scatter Plot)
        st.subheader("🎯 Matriks Profitabilitas Produk (Kuantitas vs Margin %)")
        fig = px.scatter(
            res_df,
            x="Qty_Terjual",
            y="Margin_Persen",
            size="Total_Omzet",
            color="Kategori_Produk",
            hover_name="nama_produk",
            hover_data={
                "kategori": True,
                "Rata2_Diskon_Persen": ":.1f",
                "Laba_Unit": ":,.0f",
                "Total_Laba": ":,.0f"
            },
            text="nama_produk",
            labels={
                "Qty_Terjual": "Total Terjual (Unit)",
                "Margin_Persen": "Margin Laba Bersih (%)"
            }
        )
        # Tambahkan garis batas rata-rata kuadran
        fig.add_hline(y=res_df["Margin_Persen"].mean(), line_dash="dash", line_color="gray", annotation_text="Rata-rata Margin")
        fig.add_vline(x=res_df["Qty_Terjual"].mean(), line_dash="dash", line_color="gray", annotation_text="Rata-rata Qty")
        fig.update_traces(textposition="top center")
        st.plotly_chart(fig, use_container_width=True)

        # Tabel Hasil Perhitungan
        st.subheader("📋 Rincian Perhitungan HPP & Margin per Produk")
        display_cols = [
            "nama_produk", "kategori", "Qty_Terjual", "Rata2_Harga_List",
            "Rata2_Diskon_Persen", "Harga_Jual_Nett_Unit", "HPP_Modal_Unit",
            "Biaya_Tambahan_Unit", "Laba_Unit", "Margin_Persen",
            "Total_Omzet", "Total_Laba", "Kategori_Produk"
        ]
        st.dataframe(
            res_df[display_cols].style.format({
                "Qty_Terjual": "{:,.0f}",
                "Rata2_Harga_List": "Rp {:,.0f}",
                "Rata2_Diskon_Persen": "{:.1f}%",
                "Harga_Jual_Nett_Unit": "Rp {:,.0f}",
                "HPP_Modal_Unit": "Rp {:,.0f}",
                "Biaya_Tambahan_Unit": "Rp {:,.0f}",
                "Laba_Unit": "Rp {:,.0f}",
                "Margin_Persen": "{:.2f}%",
                "Total_Omzet": "Rp {:,.0f}",
                "Total_Laba": "Rp {:,.0f}",
            }),
            use_container_width=True
        )

        # Rekomendasi Gemini AI
        st.subheader("🤖 Rekomendasi Konsultan AI (Gemini)")
        st.markdown(st.session_state.ai_advice)

        # Chat Mode Simulasi Harga
        st.subheader("💬 Simulasi Harga & Tanya Jawab AI")
        for msg in st.session_state.chat_history:
            st.chat_message(msg["role"]).write(msg["content"])

        if question := st.chat_input("Contoh: Jika diskon produk terlaris dikurangi 5%, berapa tambahan labanya?"):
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
                            system_instruction=f"Anda adalah Konsultan Akuntansi Biaya Retail. Data agregasi produk:\n{res_df[display_cols].to_string(index=False)}",
                            temperature=0.5
                        )
                    )
                    answer = response.text
                    st.session_state.chat_history.append({"role": "assistant", "content": answer})
                    st.chat_message("assistant").write(answer)
                except Exception as e:
                    st.error(f"❌ Error chat: {e}")
    else:
        missing = required_cols - set(df.columns)
        st.warning(f"⚠️ Kolom berikut tidak ditemukan di file: {', '.join(missing)}")
else:
    st.info("⬆️ Upload file `retail_indonesia_55k.csv` untuk memulai analisis.")
