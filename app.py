# ==============================================================================
# PORTAL 1: CLEAN USER LOGIN PORTAL (NO EXTRA PANELS / PURE LOGIN UI)
# ==============================================================================
if portal == "User Login Portal":
    _, col_center, _ = st.columns([1, 1.4, 1])

    with col_center:
        auth_tab1, auth_tab2 = st.tabs(["Sign In", "Register New Account"])

        with auth_tab1:
            st.subheader("User Account Login")
            st.write("Sign in with your account credentials.")

            with st.form("clean_user_login"):
                username = st.text_input("Username", placeholder="Enter your username")
                password = st.text_input("Password", type="password", placeholder="Enter your password")
                login_submitted = st.form_submit_button("Sign In", use_container_width=True)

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
                        st.success(f"Welcome back, {uname}! You have successfully signed in.")
                        st.session_state.user_failed[uname] = 0

        with auth_tab2:
            st.subheader("Create User Account")
            st.write("Register a new user account.")
            with st.form("register_user_form"):
                new_user = st.text_input("Username", placeholder="Choose a username")
                new_pass = st.text_input("Password", type="password", placeholder="Create a password")
                confirm_pass = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
                reg_btn = st.form_submit_button("Create Account", use_container_width=True)

            if reg_btn:
                if not new_user.strip() or not new_pass:
                    st.error("Username and password cannot be empty.")
                elif new_pass != confirm_pass:
                    st.error("Passwords do not match.")
                else:
                    if register_user(new_user, new_pass):
                        st.success(f"Account '{new_user.strip().lower()}' created! You can now sign in.")
                    else:
                        st.error("Username already exists.")
