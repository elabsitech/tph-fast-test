import streamlit as st
import joblib
import pandas as pd
import numpy as np
import os

# 設定網頁標題與圖示
st.set_page_config(page_title="TPH 快速檢測", page_icon="🧪")

# -------------------------------------------
# 1. 載入模型
# -------------------------------------------
@st.cache_resource
def load_prediction_model():
    # 改回相對路徑，只要檔案跟 app.py 放一起就抓得到
    model_path = "svm_model.pkl"
    scaler_path = "scaler.pkl"
    
    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        return model, scaler
    except FileNotFoundError:
        st.error(f"找不到檔案！請確認 {model_path} 與 {scaler_path} 是否存在。")
        return None, None

model, scaler = load_prediction_model()

# -------------------------------------------
# 2. 介面設計
# -------------------------------------------
st.title("🧪 現場 TPH 濃度快篩系統")
st.markdown("請輸入現場儀器測得的 **PID**, **TestKit**, 與 **土壤質地分類** 數值，系統將評估實驗室 TPH 是否可能超標。")

if model is None:
    st.stop()

# 建立輸入區塊
with st.container():
    st.subheader("📋 數據輸入")
    
    # 🌟 新增：土壤質地分類對照表 (使用 expander 讓畫面更乾淨)
    with st.expander("📌 點擊查看【土壤質地分類】對照表"):
        st.markdown("""
        | 等級 | 包含之土壤質地 |
        | :---: | :--- |
        | **1** | 黏土、坋黏土 |
        | **2** | 黏土夾砂、黏土夾礫石、坋黏土夾砂、坋黏土夾礫石 |
        | **3** | 坋土 |
        | **4** | 坋土夾砂、坋土夾礫石、坋土夾砂夾礫石 |
        | **5** | 砂 |
        | **6** | 砂夾礫石 |
        """)
    
    # 輸入欄位
    col1, col2, col3 = st.columns(3)
    
    with col1:
        pid = st.number_input("PID (ppm)", min_value=0.0, format="%.2f")
    
    with col2:
        testkit = st.number_input("TestKit", min_value=0.0, format="%.2f")
    
    with col3:
        # 標題改為土壤質地分類，但變數名稱仍為 tc，以配合模型
        tc = st.number_input("土壤質地分類 (等級)", min_value=0.0, max_value=6.0, format="%.2f")

    # 預測按鈕
    submit_btn = st.button("🚀 開始分析", use_container_width=True)

# -------------------------------------------
# 3. 預測邏輯
# -------------------------------------------
if submit_btn:
    # 整理輸入數據 (特徵名稱必須與你訓練模型時的 'PID', 'TestKit', 'TC' 一致)
    input_data = pd.DataFrame({
        'PID': [pid],
        'TestKit': [testkit],
        'TC': [tc]
    })

    try:
        # 標準化與預測
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]
        
        st.markdown("---")
        st.subheader("🔍 分析結果")

        # 顯示結果
        if prediction == 1:
            st.error("⚠️ **預測結果：超標 (High Risk)**")
            st.markdown("根據模型判斷，Lab_TPH 數值極可能 **> 1000**。")
            st.warning("💡 建議：啟動污染管控機制，並送實驗室複驗。")
        else:
            st.success("✅ **預測結果：合格 (Pass)**")
            st.markdown("根據模型判斷，Lab_TPH 數值應 **<= 1000**。")
            st.info("💡 建議：數值在安全範圍內，可繼續施工或監測。")

    except Exception as e:
        st.error(f"預測過程中發生錯誤: {e}")