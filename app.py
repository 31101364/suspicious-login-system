import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(page_title="UBA Suspicious Login System", page_icon="🛡️", layout="wide")

# ==========================================
# 1. DATABASE SETUP (SQLite)
# ==========================================
DB_FILE = "login_security.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS login_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            source_type TEXT,
            network_packet_size INTEGER,
            protocol_type TEXT,
            login_attempts INTEGER,
            session_duration REAL,
            encryption_used TEXT,
            ip_reputation_score REAL,
            failed_logins INTEGER,
            browser_type TEXT,
            unusual_time_access INTEGER,
            prediction TEXT,
            confidence REAL
        )
    """)
    conn.commit()
    conn.close()

def insert_log(data):
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO login_logs (
            timestamp, source_type, network_packet_size, protocol_type, login_attempts,
            session_duration, encryption_used, ip_reputation_score,
            failed_logins, browser_type, unusual_time_access, prediction, confidence
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, data)
    conn.commit()
    conn.close()

def insert_many_logs(records):
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.executemany("""
        INSERT INTO login_logs (
            timestamp, source_type, network_packet_size, protocol_type, login_attempts,
            session_duration, encryption_used, ip_reputation_score,
            failed_logins, browser_type, unusual_time_access, prediction, confidence
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, records)
    conn.commit()
    conn.close()

def fetch_logs():
    conn = sqlite3.connect(DB_FILE)
    df_logs = pd.read_sql_query("SELECT * FROM login_logs ORDER BY id DESC", conn)
    conn.close()
    return df_logs

def clear_logs():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM login_logs")
    conn.commit()
    conn.close()

init_db()

# ==========================================
# 2. LOAD DATA & TRAIN RANDOM FOREST MODEL
# ==========================================
@st.cache_resource
def load_and_train():
    raw_df = pd.read_csv("cybersecurity_intrusion_data.csv")
    df = raw_df.copy()
    
    # Preprocessing Pipeline (Aligned with Documentation)
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])
            
    df = df.drop(columns=["session_id"])
    cat_cols = ["protocol_type", "encryption_used", "browser_type"]
    for col in cat_cols:
        df[col] = df[col].astype(str).str.strip().str.upper()
    df = df.drop_duplicates().reset_index(drop=True)
    
    options = {col: sorted(df[col].unique().tolist()) for col in cat_cols}
    
    df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    X = df_encoded.drop(columns=["attack_detected"])
    y = df_encoded["attack_detected"]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_scaled, y)
    
    # Create a small 15-row sample CSV without target column for Batch Testing
    sample_batch = raw_df.drop(columns=["attack_detected"]).sample(n=15, random_state=42)
    
    return model, scaler, X.columns.tolist(), options, sample_batch

model, scaler, feature_cols, cat_options, sample_batch_df = load_and_train()

# ==========================================
# 3. SYSTEM USER INTERFACE (STREAMLIT)
# ==========================================
st.title("🛡️ Suspicious Login Activity Classification System")
st.markdown("**User Behavior Analytics (UBA) | Random Forest Classifier & SQLite Database**")

tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Single Login Analyzer",
    "📂 Batch CSV Log Scanner",
    "🗄️ SQL Database Logs",
    "📊 Analytics Dashboard"
])

# --- TAB 1: SINGLE LOGIN ANALYZER ---
with tab1:
    st.subheader("Single Session Behavioral Analysis")
    st.write("Input individual user login behavior parameters to classify the session in real time.")
    
    with st.form("login_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            failed_logins = st.number_input("Failed Login Attempts", min_value=0, max_value=20, value=1)
            login_attempts = st.number_input("Total Login Attempts", min_value=1, max_value=30, value=2)
            unusual_time = st.selectbox("Unusual Time Access?", options=[0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
            
        with col2:
            ip_reputation = st.slider("IP Reputation Score (0 = Safe, 1 = High Risk)", min_value=0.0, max_value=1.0, value=0.25, step=0.01)
            session_duration = st.number_input("Session Duration (seconds)", min_value=1.0, max_value=10000.0, value=300.0)
            packet_size = st.number_input("Network Packet Size (bytes)", min_value=50, max_value=2000, value=500)
            
        with col3:
            protocol = st.selectbox("Protocol Type", options=cat_options["protocol_type"])
            encryption = st.selectbox("Encryption Used", options=cat_options["encryption_used"])
            browser = st.selectbox("Browser Type", options=cat_options["browser_type"])
            
        submitted = st.form_submit_button("🚀 Classify & Save to Database", use_container_width=True)
        
    if submitted:
        input_dict = {
            "network_packet_size": packet_size,
            "protocol_type": protocol,
            "login_attempts": login_attempts,
            "session_duration": session_duration,
            "encryption_used": encryption,
            "ip_reputation_score": ip_reputation,
            "failed_logins": failed_logins,
            "browser_type": browser,
            "unusual_time_access": unusual_time
        }
        input_df = pd.DataFrame([input_dict])
        input_encoded = pd.get_dummies(input_df, columns=["protocol_type", "encryption_used", "browser_type"])
        input_encoded = input_encoded.reindex(columns=feature_cols, fill_value=0)
        input_scaled = scaler.transform(input_encoded)
        
        pred = model.predict(input_scaled)[0]
        proba = model.predict_proba(input_scaled)[0][pred] * 100
        label = "SUSPICIOUS LOGIN" if pred == 1 else "NORMAL LOGIN"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        insert_log((
            timestamp, "Single Input", packet_size, protocol, login_attempts, session_duration,
            encryption, ip_reputation, failed_logins, browser, unusual_time,
            label, round(proba, 2)
        ))
        
        st.divider()
        if pred == 1:
            st.error(f"🚨 **ALERT: {label} DETECTED!** (Confidence: {proba:.2f}%) — *Logged to SQLite Database*")
        else:
            st.success(f"✅ **STATUS: {label}** (Confidence: {proba:.2f}%) — *Logged to SQLite Database*")

# --- TAB 2: BATCH CSV LOG SCANNER ---
with tab2:
    st.subheader("Batch Login Log Scanner (CSV Upload)")
    st.write("Upload a CSV file containing multiple login session logs to classify all records simultaneously and store results in the database.")
    
    # Provide a downloadable sample batch CSV for easy testing/demo
    sample_csv = sample_batch_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📄 Download Sample Batch Test CSV (15 Unlabeled Logs)",
        data=sample_csv,
        file_name="sample_batch_login_logs.csv",
        mime="text/csv"
    )
    
    uploaded_file = st.file_uploader("Upload Login Logs CSV File", type=["csv"])
    
    if uploaded_file is not None:
        batch_raw = pd.read_csv(uploaded_file)
        st.write(f"**Uploaded File Preview ({len(batch_raw)} records):**")
        st.dataframe(batch_raw.head(5), use_container_width=True)
        
        if st.button("⚡ Scan All Logs & Save to Database", use_container_width=True):
            batch_clean = batch_raw.copy()
            
            # Drop non-feature columns if present
            for drop_col in ["session_id", "attack_detected"]:
                if drop_col in batch_clean.columns:
                    batch_clean = batch_clean.drop(columns=[drop_col])
                    
            # Apply same preprocessing
            for col in batch_clean.columns:
                if pd.api.types.is_numeric_dtype(batch_clean[col]):
                    batch_clean[col] = batch_clean[col].fillna(batch_clean[col].median())
                else:
                    batch_clean[col] = batch_clean[col].fillna("UNKNOWN").astype(str).str.strip().str.upper()
                    
            batch_encoded = pd.get_dummies(batch_clean, columns=["protocol_type", "encryption_used", "browser_type"])
            batch_encoded = batch_encoded.reindex(columns=feature_cols, fill_value=0)
            batch_scaled = scaler.transform(batch_encoded)
            
            preds = model.predict(batch_scaled)
            probas = model.predict_proba(batch_scaled)
            
            labels = ["SUSPICIOUS LOGIN" if p == 1 else "NORMAL LOGIN" for p in preds]
            confidences = [round(probas[i][preds[i]] * 100, 2) for i in range(len(preds))]
            
            result_df = batch_raw.copy()
            result_df["Classification_Result"] = labels
            result_df["Confidence (%)"] = confidences
            
            # Prepare records for SQLite batch insert
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            db_records = []
            for i, row in batch_clean.iterrows():
                db_records.append((
                    timestamp, "Batch CSV",
                    int(row["network_packet_size"]), str(row["protocol_type"]),
                    int(row["login_attempts"]), float(row["session_duration"]),
                    str(row["encryption_used"]), float(row["ip_reputation_score"]),
                    int(row["failed_logins"]), str(row["browser_type"]),
                    int(row["unusual_time_access"]), labels[i], confidences[i]
                ))
            insert_many_logs(db_records)
            
            sus_total = labels.count("SUSPICIOUS LOGIN")
            norm_total = labels.count("NORMAL LOGIN")
            
            st.success(f"✅ Batch Scan Complete! Scanned **{len(result_df)}** records ({norm_total} Normal, {sus_total} Suspicious) and saved all logs to the SQLite database.")
            st.dataframe(result_df, use_container_width=True)

# --- TAB 3: SQL DATABASE LOGS ---
with tab3:
    st.subheader("🗄️ SQLite Database Logs (`login_security.db` -> Table: `login_logs`)")
    logs_df = fetch_logs()
    
    col_a, col_b, col_c = st.columns([2, 1, 1])
    with col_a:
        filter_status = st.selectbox("Filter Records:", ["All Logs", "SUSPICIOUS LOGIN", "NORMAL LOGIN"])
    with col_b:
        st.metric("Total Saved Records", len(logs_df))
    with col_c:
        st.write("")
        if st.button("🗑️ Reset Database Logs"):
            clear_logs()
            st.rerun()
            
    if filter_status != "All Logs" and not logs_df.empty:
        logs_df = logs_df[logs_df["prediction"] == filter_status]
        
    st.dataframe(logs_df, use_container_width=True)
    
    if not logs_df.empty:
        csv_export = logs_df.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Export Database Logs to CSV", data=csv_export, file_name="database_login_logs.csv", mime="text/csv")

# --- TAB 4: ANALYTICS DASHBOARD ---
with tab4:
    st.subheader("📊 System Monitoring Summary")
    all_logs = fetch_logs()
    if all_logs.empty:
        st.info("No records in the database yet. Use 'Single Login Analyzer' or 'Batch CSV Log Scanner' first.")
    else:
        total = len(all_logs)
        suspicious_count = len(all_logs[all_logs["prediction"] == "SUSPICIOUS LOGIN"])
        normal_count = len(all_logs[all_logs["prediction"] == "NORMAL LOGIN"])
        
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Monitored Logins", total)
        m2.metric("Normal Logins", normal_count)
        m3.metric("Suspicious Logins Flagged", suspicious_count)
        
        st.bar_chart(all_logs["prediction"].value_counts())