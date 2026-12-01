import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Suspicious Login Activity Classification System",
    layout="wide"
)

DB_FILE = "login_security.db"

# --- DATABASE SETUP & MIGRATION ---
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS login_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            username TEXT,
            source_type TEXT,
            network_packet_size REAL,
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
    # Ensure username column exists if upgrading from older DB
    c.execute("PRAGMA table_info(login_logs)")
    columns = [col[1] for col in c.fetchall()]
    if "username" not in columns:
        c.execute("ALTER TABLE login_logs ADD COLUMN username TEXT DEFAULT 'system_test'")
    conn.commit()
    conn.close()

def log_to_db(row_dict):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        INSERT INTO login_logs (
            timestamp, username, source_type, network_packet_size, protocol_type,
            login_attempts, session_duration, encryption_used, ip_reputation_score,
            failed_logins, browser_type, unusual_time_access, prediction, confidence
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        row_dict.get("username", "unknown_user"),
        row_dict["source_type"],
        row_dict["network_packet_size"],
        row_dict["protocol_type"],
        row_dict["login_attempts"],
        row_dict["session_duration"],
        row_dict["encryption_used"],
        row_dict["ip_reputation_score"],
        row_dict["failed_logins"],
        row_dict["browser_type"],
        row_dict["unusual_time_access"],
        row_dict["prediction"],
        row_dict["confidence"]
    ))
    conn.commit()
    conn.close()

def fetch_logs():
    conn = sqlite3.connect(DB_FILE)
    df_logs = pd.read_sql_query("SELECT * FROM login_logs ORDER BY id DESC", conn)
    conn.close()
    return df_logs

def clear_logs():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("DELETE FROM login_logs")
    conn.commit()
    conn.close()

init_db()

# --- LOAD & TRAIN RANDOM FOREST MODEL (CACHED) ---
@st.cache_resource
def load_and_train_model():
    df = pd.read_csv("cybersecurity_intrusion_data.csv")
    df["encryption_used"] = df["encryption_used"].fillna(df["encryption_used"].mode()[0])
    if "session_id" in df.columns:
        df = df.drop(columns=["session_id"])
    df = df.drop_duplicates()

    X = df.drop(columns=["attack_detected"])
    y = df["attack_detected"]

    X_encoded = pd.get_dummies(X, columns=["protocol_type", "encryption_used", "browser_type"], drop_first=True)
    feature_columns = X_encoded.columns.tolist()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_encoded)

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_scaled, y)
    return rf_model, scaler, feature_columns

model, scaler, feature_columns = load_and_train_model()

def predict_session(input_df):
    encoded = pd.get_dummies(input_df, columns=["protocol_type", "encryption_used", "browser_type"], drop_first=True)
    for col in feature_columns:
        if col not in encoded.columns:
            encoded[col] = 0
    encoded = encoded[feature_columns]
    scaled = scaler.transform(encoded)
    preds = model.predict(scaled)
    probs = model.predict_proba(scaled)
    return preds, probs

# --- SESSION STATE FOR USER LOGIN TRACKING & PORTAL SWITCHING ---
if "role" not in st.session_state:
    st.session_state.role = "User Login Portal"
if "user_attempts" not in st.session_state:
    st.session_state.user_attempts = {}
if "user_failed" not in st.session_state:
    st.session_state.user_failed = {}
if "logged_in_user" not in st.session_state:
    st.session_state.logged_in_user = None
if "admin_authenticated" not in st.session_state:
    st.session_state.admin_authenticated = False

# Sample user accounts for live demo
VALID_USERS = {
    "juan.delacruz": "pass123",
    "maria.santos": "secure456",
    "student01": "ntc2026"
}

# --- TOP NAVIGATION BAR ---
st.title("Suspicious Login Activity Classification System")
st.caption("User Behavior Analytics (UBA) | Real-Time User Authentication & Admin Security Monitoring")

portal = st.radio(
    "Select System Portal:",
    ["User Login Portal", "Admin Security Dashboard"],
    horizontal=True
)
st.divider()

# ==============================================================================
# PORTAL 1: REAL-TIME USER LOGIN PORTAL (CONNECTED TO ADMIN SYSTEM)
# ==============================================================================
if portal == "User Login Portal":
    col_login, col_context = st.columns([1.2, 1])

    with col_login:
        st.subheader("User Account Login")
        st.write("Sign in to your account. All login behaviors are monitored in real time by the Security Classification System.")

        with st.form("real_time_user_login"):
            username = st.text_input("Username", value="juan.delacruz")
            password = st.text_input("Password", type="password", placeholder="Enter password (correct: pass123)")

            st.markdown("**Session & Network Context (Simulated Environment for Demo)**")
            c1, c2 = st.columns(2)
            with c1:
                ip_rep = st.slider("IP Reputation Risk Score", 0.0, 1.0, 0.15, 0.05)
                unusual_time = st.selectbox("Login Time Window", ["Regular Hours (0)", "Unusual / Late Night (1)"])
                browser = st.selectbox("Browser", ["CHROME", "FIREFOX", "EDGE", "SAFARI", "UNKNOWN"])
            with c2:
                protocol = st.selectbox("Network Protocol", ["TCP", "UDP", "ICMP"])
                encryption = st.selectbox("Connection Encryption", ["AES", "DES", "NONE"])
                packet_size = st.number_input("Packet Size (bytes)", 64, 5000, 500)

            login_submitted = st.form_submit_button("Sign In", use_container_width=True)

        if login_submitted:
            uname = username.strip().lower()
            st.session_state.user_attempts[uname] = st.session_state.user_attempts.get(uname, 0) + 1
            is_valid_password = (uname in VALID_USERS and VALID_USERS[uname] == password)

            if not is_valid_password:
                st.session_state.user_failed[uname] = st.session_state.user_failed.get(uname, 0) + 1

            total_att = st.session_state.user_attempts[uname]
            failed_att = st.session_state.user_failed.get(uname, 0)
            unusual_val = 1 if "1" in unusual_time else 0
            sess_dur = 45.0 if failed_att >= 3 else 320.0

            # Run Real-Time Random Forest Classification
            sample_df = pd.DataFrame([{
                "network_packet_size": packet_size,
                "protocol_type": protocol,
                "login_attempts": total_att,
                "session_duration": sess_dur,
                "encryption_used": encryption,
                "ip_reputation_score": ip_rep,
                "failed_logins": failed_att,
                "browser_type": browser,
                "unusual_time_access": unusual_val
            }])

            preds, probs = predict_session(sample_df)
            pred_label = "SUSPICIOUS LOGIN" if preds[0] == 1 else "NORMAL LOGIN"
            conf = round(float(probs[0][preds[0]]) * 100, 2)

            # Save directly to Admin SQLite Database
            log_to_db({
                "username": uname,
                "source_type": "Live User Login",
                "network_packet_size": packet_size,
                "protocol_type": protocol,
                "login_attempts": total_att,
                "session_duration": sess_dur,
                "encryption_used": encryption,
                "ip_reputation_score": ip_rep,
                "failed_logins": failed_att,
                "browser_type": browser,
                "unusual_time_access": unusual_val,
                "prediction": pred_label,
                "confidence": conf
            })

            # Feedback to User + Real-Time Classification Result
            if not is_valid_password:
                st.warning(f"Invalid credentials for '{uname}'. Failed attempts recorded: {failed_att}")
            else:
                st.success(f"Welcome back, {uname}! Login authenticated.")

            if pred_label == "SUSPICIOUS LOGIN":
                st.error(f"REAL-TIME SECURITY FLAG: {pred_label} (Confidence: {conf}%) — Alert sent to Admin Dashboard.")
            else:
                st.info(f"REAL-TIME SECURITY STATUS: {pred_label} (Confidence: {conf}%) — Session logged.")

    with col_context:
        st.subheader("Demo Test Accounts & Behavior Guide")
        st.markdown("""
        **Valid User Credentials:**
        * `juan.delacruz` / `pass123`
        * `maria.santos` / `secure456`
        * `student01` / `ntc2026`

        **How Real-Time Detection Works:**
        1. **Normal Login:** Enter valid credentials (`juan.delacruz` / `pass123`) with default safe settings. System logs **NORMAL LOGIN**.
        2. **Brute-Force / Suspicious Login:** Enter wrong passwords 3+ times, OR select **Unusual / Late Night (1)** + high **IP Reputation Risk (0.85)** + **UNKNOWN** browser. System flags **SUSPICIOUS LOGIN** in real time.
        3. Switch to **Admin Security Dashboard** above to view the live logs and updated graphs.
        """)
        if st.button("Reset Current Session Attempt Counters"):
            st.session_state.user_attempts = {}
            st.session_state.user_failed = {}
            st.success("Session counters cleared.")

# ==============================================================================
# PORTAL 2: ADMIN SECURITY DASHBOARD (CLASSIFICATION SYSTEM + GRAPHS)
# ==============================================================================
else:
    if not st.session_state.admin_authenticated:
        st.subheader("Admin Security Portal Login")
        with st.form("admin_login_form"):
            admin_user = st.text_input("Admin Username", value="admin")
            admin_pass = st.text_input("Admin Password", type="password", placeholder="Enter admin password (admin123)")
            admin_btn = st.form_submit_button("Access Admin Dashboard")
            if admin_btn:
                if admin_user == "admin" and admin_pass == "admin123":
                    st.session_state.admin_authenticated = True
                    st.rerun()
                else:
                    st.error("Invalid Admin credentials. (Demo: admin / admin123)")
    else:
        col_head, col_logout = st.columns([6, 1])
        with col_head:
            st.subheader("Admin Security Operations Center")
        with col_logout:
            if st.button("Lock Admin"):
                st.session_state.admin_authenticated = False
                st.rerun()

        tab1, tab2, tab3, tab4 = st.tabs([
            "Analytics Dashboard",
            "SQL Database Logs",
            "Single Login Analyzer",
            "Batch CSV Log Scanner"
        ])

        # --- TAB 1: ANALYTICS DASHBOARD (WITH REAL GRAPHS) ---
        with tab1:
            st.subheader("Real-Time Login Security Analytics & Graphs")
            df_all = fetch_logs()

            if df_all.empty:
                st.info("No login activity recorded yet. Go to 'User Login Portal' and sign in to generate real-time logs and graphs.")
            else:
                total_logs = len(df_all)
                suspicious_count = len(df_all[df_all["prediction"] == "SUSPICIOUS LOGIN"])
                normal_count = len(df_all[df_all["prediction"] == "NORMAL LOGIN"])
                suspicious_rate = round((suspicious_count / total_logs) * 100, 1)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Total Monitored Logins", total_logs)
                m2.metric("Normal Logins", normal_count)
                m3.metric("Suspicious Logins Flagged", suspicious_count)
                m4.metric("Threat Detection Rate", f"{suspicious_rate}%")

                st.divider()

                g1, g2 = st.columns(2)
                with g1:
                    st.markdown("**1. Classification Breakdown (Normal vs. Suspicious)**")
                    status_counts = df_all["prediction"].value_counts()
                    st.bar_chart(status_counts, color="#d9534f")

                with g2:
                    st.markdown("**2. Login Activity by User Account**")
                    user_breakdown = df_all.groupby(["username", "prediction"]).size().unstack(fill_value=0)
                    st.bar_chart(user_breakdown)

                g3, g4 = st.columns(2)
                with g3:
                    st.markdown("**3. Failed Logins Trend Across Recent Sessions**")
                    trend_df = df_all.sort_values("id")[["id", "failed_logins", "login_attempts"]].set_index("id")
                    st.line_chart(trend_df)

                with g4:
                    st.markdown("**4. Detections by Browser Type**")
                    browser_breakdown = df_all.groupby(["browser_type", "prediction"]).size().unstack(fill_value=0)
                    st.bar_chart(browser_breakdown)

        # --- TAB 2: SQL DATABASE LOGS ---
        with tab2:
            st.subheader("SQLite Database Logs (login_security.db)")
            df_logs = fetch_logs()

            c_filter, c_count, c_clear = st.columns([2, 2, 1])
            with c_filter:
                filter_opt = st.selectbox("Filter Records", ["All Logs", "SUSPICIOUS LOGIN", "NORMAL LOGIN"])
            with c_count:
                st.metric("Total Stored Records", len(df_logs))
            with c_clear:
                if st.button("Reset Database Logs"):
                    clear_logs()
                    st.rerun()

            if not df_logs.empty:
                if filter_opt != "All Logs":
                    df_logs = df_logs[df_logs["prediction"] == filter_opt]
                st.dataframe(df_logs, use_container_width=True)
                csv_export = df_logs.to_csv(index=False).encode("utf-8")
                st.download_button("Export Database Logs (CSV)", csv_export, "security_audit_logs.csv", "text/csv")
            else:
                st.info("Database is currently empty.")

        # --- TAB 3: SINGLE LOGIN ANALYZER ---
        with tab3:
            st.subheader("Manual Single Session Behavioral Simulation")
            with st.form("single_analyzer_form"):
                c1, c2, c3 = st.columns(3)
                with c1:
                    sim_user = st.text_input("Target Username", value="test.user")
                    failed_logins = st.number_input("Failed Login Attempts", 0, 20, 1)
                    login_attempts = st.number_input("Total Login Attempts", 1, 30, 2)
                with c2:
                    ip_reputation = st.slider("IP Reputation Score (0 = Safe, 1 = High Risk)", 0.0, 1.0, 0.25, 0.05)
                    session_duration = st.number_input("Session Duration (seconds)", 1.0, 10000.0, 300.0)
                    unusual_time = st.selectbox("Unusual Time Access?", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
                with c3:
                    protocol_type = st.selectbox("Protocol Type", ["TCP", "UDP", "ICMP"])
                    encryption_used = st.selectbox("Encryption Used", ["AES", "DES", "NONE"])
                    browser_type = st.selectbox("Browser Type", ["CHROME", "FIREFOX", "EDGE", "SAFARI", "UNKNOWN"])
                    network_packet_size = st.number_input("Network Packet Size (bytes)", 64, 5000, 500)

                submit_sim = st.form_submit_button("Classify & Save to Database", use_container_width=True)

            if submit_sim:
                sim_df = pd.DataFrame([{
                    "network_packet_size": network_packet_size,
                    "protocol_type": protocol_type,
                    "login_attempts": login_attempts,
                    "session_duration": session_duration,
                    "encryption_used": encryption_used,
                    "ip_reputation_score": ip_reputation,
                    "failed_logins": failed_logins,
                    "browser_type": browser_type,
                    "unusual_time_access": unusual_time
                }])
                preds, probs = predict_session(sim_df)
                label = "SUSPICIOUS LOGIN" if preds[0] == 1 else "NORMAL LOGIN"
                conf = round(float(probs[0][preds[0]]) * 100, 2)

                log_to_db({
                    "username": sim_user,
                    "source_type": "Admin Simulator",
                    "network_packet_size": network_packet_size,
                    "protocol_type": protocol_type,
                    "login_attempts": login_attempts,
                    "session_duration": session_duration,
                    "encryption_used": encryption_used,
                    "ip_reputation_score": ip_reputation,
                    "failed_logins": failed_logins,
                    "browser_type": browser_type,
                    "unusual_time_access": unusual_time,
                    "prediction": label,
                    "confidence": conf
                })

                if label == "SUSPICIOUS LOGIN":
                    st.error(f"ALERT: {label} (Confidence: {conf}%) — Logged to SQLite database.")
                else:
                    st.success(f"STATUS: {label} (Confidence: {conf}%) — Logged to SQLite database.")

        # --- TAB 4: BATCH CSV LOG SCANNER ---
        with tab4:
            st.subheader("Batch CSV Log Scanner")
            uploaded_file = st.file_uploader("Upload Login Logs CSV", type=["csv"])
            if uploaded_file is not None:
                batch_df = pd.read_csv(uploaded_file)
                st.write("Preview of Uploaded Data:", batch_df.head())
                if st.button("Scan All Logs & Save to Database"):
                    required_cols = [
                        "network_packet_size", "protocol_type", "login_attempts",
                        "session_duration", "encryption_used", "ip_reputation_score",
                        "failed_logins", "browser_type", "unusual_time_access"
                    ]
                    batch_df["encryption_used"] = batch_df["encryption_used"].fillna("AES")
                    preds, probs = predict_session(batch_df[required_cols])

                    results = []
                    for i, row in batch_df.iterrows():
                        lbl = "SUSPICIOUS LOGIN" if preds[i] == 1 else "NORMAL LOGIN"
                        cnf = round(float(probs[i][preds[i]]) * 100, 2)
                        uname = row["username"] if "username" in batch_df.columns else f"batch_user_{i+1}"
                        log_to_db({
                            "username": uname,
                            "source_type": "Batch CSV",
                            "network_packet_size": row["network_packet_size"],
                            "protocol_type": row["protocol_type"],
                            "login_attempts": row["login_attempts"],
                            "session_duration": row["session_duration"],
                            "encryption_used": row["encryption_used"],
                            "ip_reputation_score": row["ip_reputation_score"],
                            "failed_logins": row["failed_logins"],
                            "browser_type": row["browser_type"],
                            "unusual_time_access": row["unusual_time_access"],
                            "prediction": lbl,
                            "confidence": cnf
                        })
                        results.append(lbl)

                    batch_df["Classification_Result"] = results
                    st.success(f"Scanned and saved {len(batch_df)} records to SQLite database.")
                    st.dataframe(batch_df, use_container_width=True)
