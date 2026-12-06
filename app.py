import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import random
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
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password TEXT,
            created_at TEXT
        )
    """)
    c.execute("PRAGMA table_info(login_logs)")
    columns = [col[1] for col in c.fetchall()]
    if "username" not in columns:
        c.execute("ALTER TABLE login_logs ADD COLUMN username TEXT DEFAULT 'system_test'")

    c.execute("SELECT COUNT(*) FROM users")
    if c.fetchone()[0] == 0:
        default_users = [
            ("juan.delacruz", "pass123", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            ("maria.santos", "secure456", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            ("student01", "ntc2026", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        ]
        c.executemany("INSERT INTO users (username, password, created_at) VALUES (?, ?, ?)", default_users)

    conn.commit()
    conn.close()

def register_user(username, password):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    try:
        c.execute(
            "INSERT INTO users (username, password, created_at) VALUES (?, ?, ?)",
            (username.strip().lower(), password, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()

def verify_user(username, password):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT password FROM users WHERE username = ?", (username.strip().lower(),))
    row = c.fetchone()
    conn.close()
    return bool(row and row[0] == password)

def get_all_users():
    conn = sqlite3.connect(DB_FILE)
    df_users = pd.read_sql_query("SELECT username, created_at FROM users ORDER BY created_at DESC", conn)
    conn.close()
    return df_users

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

# --- AUTOMATIC BACKEND TELEMETRY CAPTURE (HIDDEN FROM USER) ---
def capture_backend_telemetry(failed_att, total_att):
    # Check actual system hour (12 AM - 5 AM = unusual time)
    current_hour = datetime.now().hour
    unusual_val = 1 if (current_hour < 6 or current_hour >= 23) else 0

    # Simulate realistic backend network sensor behavior based on attempt anomalies
    if failed_att >= 3 or total_att >= 5:
        ip_rep = round(random.uniform(0.75, 0.95), 2)
        browser = random.choice(["UNKNOWN", "FIREFOX"])
        protocol = random.choice(["TCP", "ICMP"])
        encryption = random.choice(["DES", "NONE"])
        packet_size = random.randint(1100, 1800)
        sess_dur = round(random.uniform(15.0, 60.0), 1)
    else:
        ip_rep = round(random.uniform(0.05, 0.25), 2)
        browser = "CHROME"
        protocol = "TCP"
        encryption = "AES"
        packet_size = random.randint(400, 650)
        sess_dur = round(random.uniform(250.0, 500.0), 1)

    return {
        "network_packet_size": packet_size,
        "protocol_type": protocol,
        "login_attempts": total_att,
        "session_duration": sess_dur,
        "encryption_used": encryption,
        "ip_reputation_score": ip_rep,
        "failed_logins": failed_att,
        "browser_type": browser,
        "unusual_time_access": unusual_val
    }

# --- SESSION STATE ---
if "user_attempts" not in st.session_state:
    st.session_state.user_attempts = {}
if "user_failed" not in st.session_state:
    st.session_state.user_failed = {}
if "admin_authenticated" not in st.session_state:
    st.session_state.admin_authenticated = False
if "logged_in_user" not in st.session_state:
    st.session_state.logged_in_user = None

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
# PORTAL 1: FULL-WIDTH PROFESSIONAL USER PORTAL (NO EMOJIS, PAPER-ALIGNED)
# ==============================================================================
if portal == "User Login Portal":
    # IF USER IS SIGNED IN -> FULL-WIDTH USER ACCOUNT DASHBOARD
    if st.session_state.logged_in_user is not None:
        current_u = st.session_state.logged_in_user

        # Top User Bar
        head_col1, head_col2 = st.columns([5, 1])
        with head_col1:
            st.subheader(f"User Account Dashboard — {current_u}")
            st.caption("Account Management & Personal Session Activity")
        with head_col2:
            if st.button("Sign Out", type="primary", use_container_width=True):
                st.session_state.logged_in_user = None
                st.rerun()

        st.divider()

        # Fetch user-specific records from SQLite (without exposing Admin AI flags)
        conn = sqlite3.connect(DB_FILE)
        user_logs_df = pd.read_sql_query(
            "SELECT timestamp, browser_type, protocol_type, failed_logins FROM login_logs WHERE username = ? ORDER BY id DESC",
            conn,
            params=(current_u,)
        )
        user_info_df = pd.read_sql_query(
            "SELECT created_at FROM users WHERE username = ?",
            conn,
            params=(current_u,)
        )
        conn.close()

        created_date = user_info_df["created_at"].iloc[0] if not user_info_df.empty else "N/A"
        total_user_events = len(user_logs_df)
        last_login_time = user_logs_df["timestamp"].iloc[0] if not user_logs_df.empty else "Just now"

        # 4 Full-Width KPI Metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Signed-In User", current_u)
        m2.metric("Account Status", "Active")
        m3.metric("Total Recorded Sessions", total_user_events)
        m4.metric("Last Activity", last_login_time)

        st.divider()

        # Two-Column Main User Workspace
        tab_overview, tab_security = st.tabs(["My Sign-In Activity", "Account & Password Settings"])

        with tab_overview:
            st.markdown("**Personal Session History**")
            st.caption("Review your recent account sign-in timestamps and device browser records.")

            if not user_logs_df.empty:
                # Format clean user-facing table (hides Admin ML prediction/confidence scores)
                display_df = user_logs_df.copy()
                display_df["Authentication Status"] = display_df["failed_logins"].apply(
                    lambda x: "Failed Attempt" if x > 0 else "Verified Sign-In"
                )
                display_df = display_df[["timestamp", "browser_type", "Authentication Status"]]
                display_df.columns = ["Timestamp", "Browser Detected", "Status"]
                st.dataframe(display_df, use_container_width=True, hide_index=True)
            else:
                st.info("No recent session history available for this account.")

        with tab_security:
            col_profile, col_pass = st.columns(2)

            with col_profile:
                with st.container(border=True):
                    st.markdown("**Account Profile Details**")
                    st.write(f"**Username:** {current_u}")
                    st.write(f"**Role:** Standard End-User")
                    st.write(f"**Member Since:** {created_date}")
                    st.write("**Session Monitoring:** Enabled (Automated Background Protection)")

            with col_pass:
                with st.container(border=True):
                    st.markdown("**Update Account Password**")
                    with st.form("change_password_form", border=False):
                        old_pw = st.text_input("Current Password", type="password")
                        new_pw = st.text_input("New Password", type="password")
                        conf_pw = st.text_input("Confirm New Password", type="password")
                        update_pw_btn = st.form_submit_button("Save New Password", type="primary", use_container_width=True)

                    if update_pw_btn:
                        if not old_pw or not new_pw:
                            st.error("All password fields are required.")
                        elif not verify_user(current_u, old_pw):
                            st.error("Current password is incorrect.")
                        elif new_pw != conf_pw:
                            st.error("New passwords do not match.")
                        else:
                            conn = sqlite3.connect(DB_FILE)
                            c = conn.cursor()
                            c.execute("UPDATE users SET password = ? WHERE username = ?", (new_pw, current_u))
                            conn.commit()
                            conn.close()
                            st.success("Password updated successfully.")

    # IF NOT SIGNED IN -> CLEAN SPLIT SCREEN (LEFT: SYSTEM OVERVIEW, RIGHT: SIGN IN / REGISTER)
    else:
        col_left, col_right = st.columns([1.2, 1])

        with col_left:
            st.subheader("Enterprise User Access Portal")
            st.write(
                "Sign in to access your user workspace and review your personal session history. "
                "All authentication events are protected by automated behavioral analytics."
            )
            st.divider()
            st.markdown("**Portal Capabilities**")
            st.markdown(
                "- **Unified Account Access:** Secure credential verification backed by relational database storage.\n"
                "- **Personal Activity Log:** Transparent view of your recent sign-in timestamps and browser sessions.\n"
                "- **Credential Management:** Self-service password updates and account registration."
            )

        with col_right:
            with st.container(border=True):
                auth_tab1, auth_tab2 = st.tabs(["Login", "Register Account"])

                with auth_tab1:
                    with st.form("clean_user_login", border=False):
                        username = st.text_input("Username", placeholder="Enter your username")
                        password = st.text_input("Password", type="password", placeholder="Enter your password")
                        st.markdown(
            """
            <style>
            div[data-testid="stForm"]:has(input[placeholder="Enter your username"]) div[data-testid="stFormSubmitButton"] > button {
                background-color: #16a34a !important;
                border-color: #16a34a !important;
                color: #ffffff !important;
            }
            div[data-testid="stForm"]:has(input[placeholder="Enter your username"]) div[data-testid="stFormSubmitButton"] > button:hover {
                background-color: #15803d !important;
                border-color: #15803d !important;
                color: #ffffff !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        login_submitted = st.form_submit_button("Login", type="primary", use_container_width=True)
             
                    if login_submitted:
                        uname = username.strip().lower()
                        if not uname or not password:
                            st.error("Please enter both username and password.")
                        else:
                            st.session_state.user_attempts[uname] = st.session_state.user_attempts.get(uname, 0) + 1
                            is_valid_password = verify_user(uname, password)

                            if not is_valid_password:
                                st.session_state.user_failed[uname] = st.session_state.user_failed.get(uname, 0) + 1

                            total_att = st.session_state.user_attempts[uname]
                            failed_att = st.session_state.user_failed.get(uname, 0)

                            # Silent background telemetry capture
                            telemetry = capture_backend_telemetry(failed_att, total_att)
                            sample_df = pd.DataFrame([telemetry])

                            preds, probs = predict_session(sample_df)
                            pred_label = "SUSPICIOUS LOGIN" if preds[0] == 1 else "NORMAL LOGIN"
                            conf = round(float(probs[0][preds[0]]) * 100, 2)

                            # Log silently to Admin SQLite Database
                            log_record = {
                                "username": uname,
                                "source_type": "Live User Portal",
                                "prediction": pred_label,
                                "confidence": conf
                            }
                            log_record.update(telemetry)
                            log_to_db(log_record)

                            if not is_valid_password:
                                st.error("Invalid username or password. Please try again.")
                            else:
                                st.session_state.user_failed[uname] = 0
                                st.session_state.logged_in_user = uname
                                st.rerun()

                with auth_tab2:
                    with st.form("register_user_form", border=False):
                        new_user = st.text_input("Username", placeholder="Choose a username")
                        new_pass = st.text_input("Password", type="password", placeholder="Create a password")
                        confirm_pass = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
                        reg_btn = st.form_submit_button("Create Account", type="primary", use_container_width=True)

                    if reg_btn:
                        if not new_user.strip() or not new_pass:
                            st.error("Username and password cannot be empty.")
                        elif new_pass != confirm_pass:
                            st.error("Passwords do not match.")
                        else:
                            if register_user(new_user, new_pass):
                                st.success(f"Account '{new_user.strip().lower()}' created. You may now sign in.")
                            else:
                                st.error("Username already exists.")

# ==============================================================================
# PORTAL 2: ADMIN SECURITY DASHBOARD (FULL TELEMETRY & ANALYTICS ACCESS)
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
                    st.error("Invalid Admin credentials.")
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
            "Admin Behavioral Simulator",
            "Batch CSV Log Scanner"
        ])

        with tab1:
            st.subheader("Real-Time Login Security Analytics & Graphs")
            df_all = fetch_logs()

            if df_all.empty:
                st.info("No login activity recorded yet. Have a user sign in via 'User Login Portal' to generate live telemetry and graphs.")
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
                    st.bar_chart(df_all["prediction"].value_counts(), color="#d9534f")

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

        with tab3:
            st.subheader("Admin Session & Network Context Simulator")
            st.caption("Authorized Admin tool for testing custom network & behavioral telemetry.")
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
                    normal_count = results.count("NORMAL LOGIN")
                    suspicious_count = results.count("SUSPICIOUS LOGIN")
                    st.success(
                        f"Batch Scan Complete! Scanned {len(batch_df)} records "
                        f"({normal_count} Normal, {suspicious_count} Suspicious) "
                        f"and saved all logs to the SQLite database."
                    )
                    st.dataframe(batch_df, use_container_width=True)
