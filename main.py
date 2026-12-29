import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import sqlite3
import hashlib
import secrets
import os
import plotly.express as px

from PIL import Image
from datetime import datetime


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ECO VISION AI",
    page_icon="🌱",
    layout="wide"
)


# =====================================================
# CONFIGURATION
# =====================================================

MODEL_PATH = "eco_vision_model.keras"
DATABASE = "eco_vision_history.db"

CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

IMAGE_SIZE = (180, 180)

CO2_FACTORS = {
    "cardboard": 0.9,
    "glass": 0.3,
    "metal": 4.0,
    "paper": 1.0,
    "plastic": 1.5,
    "trash": 0.0
}

ECO_POINTS = {
    "cardboard": 10,
    "glass": 10,
    "metal": 15,
    "paper": 10,
    "plastic": 10,
    "trash": 0
}


# =====================================================
# DETAILED RECYCLING INFORMATION
# =====================================================

RECYCLING_GUIDE = {

    "cardboard": {
        "title": "Cardboard Recycling",

        "steps": [
            "Remove tape, plastic covers and other non-cardboard materials.",
            "Flatten cardboard boxes to save storage space.",
            "Make sure the cardboard is clean and dry.",
            "Separate wet or oil-contaminated cardboard.",
            "Send it to a paper or cardboard recycling facility."
        ],

        "preparation": "Keep cardboard dry and free from food stains.",

        "benefits": "Recycling cardboard reduces deforestation, saves energy and reduces landfill waste.",

        "disposal": "Heavily contaminated cardboard should be disposed of according to local waste rules."
    },

    "glass": {
        "title": "Glass Recycling",

        "steps": [
            "Empty the glass bottle or container.",
            "Rinse it to remove leftover liquids and food.",
            "Remove lids and caps if required by local rules.",
            "Separate broken glass carefully.",
            "Place recyclable glass in the designated collection bin."
        ],

        "preparation": "Handle broken glass carefully and follow local collection instructions.",

        "benefits": "Glass can be recycled repeatedly without losing its basic quality, helping conserve raw materials.",

        "disposal": "Do not mix broken glass with ordinary recyclables unless your local facility accepts it."
    },

    "metal": {
        "title": "Metal Recycling",

        "steps": [
            "Empty aluminium cans and metal containers.",
            "Rinse away food residue.",
            "Separate metal from plastic and paper components where possible.",
            "Collect aluminium and steel items for recycling.",
            "Send them to an authorised metal recycling facility."
        ],

        "preparation": "Keep metal containers reasonably clean and dry.",

        "benefits": "Metal recycling saves energy, conserves natural resources and reduces mining requirements.",

        "disposal": "Sharp metal pieces should be handled safely. Never place hazardous chemical containers in ordinary recycling."
    },

    "paper": {
        "title": "Paper Recycling",

        "steps": [
            "Collect newspapers, notebooks and clean paper.",
            "Remove plastic covers, spiral bindings and other non-paper materials.",
            "Keep paper dry and clean.",
            "Separate heavily contaminated paper.",
            "Send recyclable paper to a paper recycling centre."
        ],

        "preparation": "Avoid mixing paper with food waste, oil or liquids.",

        "benefits": "Paper recycling helps conserve trees, water and energy while reducing landfill waste.",

        "disposal": "Greasy or heavily food-contaminated paper may not be suitable for conventional paper recycling."
    },

    "plastic": {
        "title": "Plastic Recycling",

        "steps": [
            "Empty the plastic container completely.",
            "Rinse it to remove food and liquid residue.",
            "Check the recycling symbol and plastic type.",
            "Separate caps and labels if required by local rules.",
            "Place accepted plastic items in the designated recycling bin."
        ],

        "preparation": "Make sure containers are reasonably clean and follow local plastic collection guidelines.",

        "benefits": "Plastic recycling reduces plastic pollution, conserves petroleum resources and decreases landfill waste.",

        "disposal": "Not all plastics are recyclable. Check local facilities before placing plastic items in recycling bins."
    },

    "trash": {
        "title": "General Waste Management",

        "steps": [
            "Check whether the item can be reused.",
            "Identify whether it can be recycled or composted.",
            "Separate hazardous materials such as batteries and chemicals.",
            "Place remaining non-recyclable waste in the appropriate general-waste bin.",
            "Follow your local municipal waste disposal guidelines."
        ],

        "preparation": "Separate hazardous, electronic and wet waste from ordinary household waste.",

        "benefits": "Proper waste segregation reduces pollution, protects public health and improves waste management.",

        "disposal": "Use authorised collection facilities for hazardous waste, batteries and electronic waste."
    }
}


# =====================================================
# DATABASE CONNECTION
# =====================================================

def get_connection():

    return sqlite3.connect(
        DATABASE,
        check_same_thread=False
    )


# =====================================================
# DATABASE INITIALIZATION
# =====================================================

def initialize_database():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            created_at TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            filename TEXT,
            category TEXT,
            confidence REAL,
            timestamp TEXT,
            weight_grams REAL DEFAULT 0,
            co2_savings REAL DEFAULT 0,
            eco_points INTEGER DEFAULT 0
        )
    """)

    cursor.execute("PRAGMA table_info(predictions)")

    existing_columns = [
        row[1] for row in cursor.fetchall()
    ]

    required_columns = {
        "username": "TEXT",
        "weight_grams": "REAL DEFAULT 0",
        "co2_savings": "REAL DEFAULT 0",
        "eco_points": "INTEGER DEFAULT 0"
    }

    for column, column_type in required_columns.items():

        if column not in existing_columns:

            cursor.execute(
                f"ALTER TABLE predictions ADD COLUMN {column} {column_type}"
            )

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS activity_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            activity TEXT NOT NULL,
            details TEXT,
            timestamp TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


initialize_database()


# =====================================================
# PASSWORD SECURITY
# =====================================================

def hash_password(password, salt):

    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        200000
    ).hex()


# =====================================================
# ACTIVITY TRACKING
# =====================================================

def log_activity(username, activity, details=""):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO activity_log
        (username, activity, details, timestamp)
        VALUES (?, ?, ?, ?)
    """, (
        username,
        activity,
        details,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()


def get_activity():

    conn = get_connection()

    df = pd.read_sql_query(
        "SELECT * FROM activity_log ORDER BY id DESC",
        conn
    )

    conn.close()

    return df


# =====================================================
# USER REGISTRATION
# =====================================================

def register_user(username, password):

    username = username.strip()

    if len(username) < 3:

        return False, "Username must contain at least 3 characters."

    if len(password) < 6:

        return False, "Password must contain at least 6 characters."

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT id FROM users WHERE username = ?",
        (username,)
    )

    if cursor.fetchone():

        conn.close()

        return False, "Username already exists."

    cursor.execute("SELECT COUNT(*) FROM users")

    user_count = cursor.fetchone()[0]

    role = "admin" if user_count == 0 else "user"

    salt = secrets.token_hex(16)

    password_hash = hash_password(
        password,
        salt
    )

    cursor.execute("""
        INSERT INTO users
        (username, password_hash, salt, role, created_at)
        VALUES (?, ?, ?, ?, ?)
    """, (
        username,
        password_hash,
        salt,
        role,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()

    log_activity(
        username,
        "Registration",
        f"New account created with role: {role.upper()}"
    )

    if role == "admin":

        return True, "Account created! You are the first administrator."

    return True, "Account created successfully. Please log in."


# =====================================================
# USER LOGIN
# =====================================================

def authenticate_user(username, password):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT password_hash, salt, role
        FROM users
        WHERE username = ?
    """, (username.strip(),))

    result = cursor.fetchone()

    conn.close()

    if not result:
        return None

    stored_hash, salt, role = result

    entered_hash = hash_password(
        password,
        salt
    )

    if secrets.compare_digest(stored_hash, entered_hash):

        return role

    return None


# =====================================================
# MODEL LOADING
# =====================================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):

        return None

    return tf.keras.models.load_model(MODEL_PATH)


model = load_model()


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background:
    radial-gradient(circle at top left, #123d2b, transparent 40%),
    linear-gradient(135deg, #06150f, #0b2018, #10291d);
    color: white;
}

h1, h2, h3 {
    color: #39ff88 !important;
}

p, label, span {
    color: #d5eadc;
}

div[data-testid="stMetric"] {
    background: rgba(31, 90, 58, 0.25);
    border: 1px solid #247c4a;
    padding: 18px;
    border-radius: 15px;
}

div[data-testid="stMetricValue"] {
    color: #39ff88;
}

.stButton > button {
    background: linear-gradient(90deg, #168c4b, #39ff88);
    color: #06150f;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    padding: 10px 20px;
}

.stButton > button:hover {
    background: #7dffad;
    color: #06150f;
}

section[data-testid="stSidebar"] {
    background: #071b12;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# SAVE PREDICTION
# =====================================================

def save_prediction(
    username,
    filename,
    category,
    confidence,
    weight_grams,
    co2_savings,
    eco_points
):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO predictions
        (
            username,
            filename,
            category,
            confidence,
            timestamp,
            weight_grams,
            co2_savings,
            eco_points
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        username,
        filename,
        category,
        confidence,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        weight_grams,
        co2_savings,
        eco_points
    ))

    conn.commit()
    conn.close()


# =====================================================
# GET PREDICTIONS
# =====================================================

def get_predictions(username=None):

    conn = get_connection()

    if username:

        df = pd.read_sql_query(
            """
            SELECT * FROM predictions
            WHERE username = ?
            ORDER BY id DESC
            """,
            conn,
            params=(username,)
        )

    else:

        df = pd.read_sql_query(
            "SELECT * FROM predictions ORDER BY id DESC",
            conn
        )

    conn.close()

    return df


# =====================================================
# ADMIN USER MANAGEMENT
# =====================================================

def delete_user(user_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT username, role FROM users WHERE id = ?",
        (user_id,)
    )

    user = cursor.fetchone()

    if not user:

        conn.close()

        return False, "User not found."

    username, role = user

    if role == "admin":

        conn.close()

        return False, "Administrator accounts cannot be deleted here."

    cursor.execute(
        "DELETE FROM users WHERE id = ? AND role = 'user'",
        (user_id,)
    )

    conn.commit()
    conn.close()

    log_activity(
        st.session_state.username,
        "User Deletion",
        f"Deleted user account: {username}"
    )

    return True, f"User {username} deleted successfully."


# =====================================================
# LOGIN AND SIGNUP PAGE
# =====================================================

def authentication_page():

    st.markdown(
        "<h1 style='text-align:center;'>🌱 ECO VISION AI</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;'>"
        "AI-POWERED SMART WASTE CLASSIFICATION SYSTEM"
        "</p>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    left, right = st.columns([1, 1])

    with left:

        st.markdown("## ♻️ Welcome to ECO VISION AI")

        st.write(
            "An intelligent waste classification platform "
            "that uses Artificial Intelligence to identify "
            "different types of waste."
        )

        st.write("### Our Features")

        st.write("🌱 AI-powered waste classification")
        st.write("📊 Personal analytics dashboard")
        st.write("🗂️ Prediction history")
        st.write("🌍 Environmental impact tracking")
        st.write("🏆 Eco Points system")
        st.write("♻️ Smart recycling guide")

    with right:

        login_tab, signup_tab = st.tabs([
            "🔐 Login",
            "📝 Sign Up"
        ])

        with login_tab:

            st.subheader("Login to Your Account")

            login_username = st.text_input(
                "Username",
                key="login_username"
            )

            login_password = st.text_input(
                "Password",
                type="password",
                key="login_password"
            )

            if st.button("LOGIN", use_container_width=True):

                role = authenticate_user(
                    login_username,
                    login_password
                )

                if role:

                    st.session_state.logged_in = True

                    st.session_state.username = login_username.strip()

                    st.session_state.role = role

                    log_activity(
                        login_username.strip(),
                        "Login",
                        "User logged in successfully"
                    )

                    st.success("Login successful!")

                    st.rerun()

                else:

                    st.error("Invalid username or password.")

        with signup_tab:

            st.subheader("Create a New Account")

            signup_username = st.text_input(
                "Choose Username",
                key="signup_username"
            )

            signup_password = st.text_input(
                "Choose Password",
                type="password",
                key="signup_password"
            )

            confirm_password = st.text_input(
                "Confirm Password",
                type="password",
                key="confirm_password"
            )

            if st.button("CREATE ACCOUNT", use_container_width=True):

                if signup_password != confirm_password:

                    st.error("Passwords do not match.")

                else:

                    success, message = register_user(
                        signup_username,
                        signup_password
                    )

                    if success:

                        st.success(message)

                    else:

                        st.error(message)


# =====================================================
# ADMIN DASHBOARD
# =====================================================

def admin_dashboard():

    st.title("🛡️ Admin Dashboard")

    st.write(
        "Welcome, Administrator. "
        "Monitor users, predictions and system activity."
    )

    conn = get_connection()

    users_df = pd.read_sql_query(
        "SELECT id, username, role, created_at FROM users",
        conn
    )

    predictions_df = pd.read_sql_query(
        "SELECT * FROM predictions ORDER BY id DESC",
        conn
    )

    conn.close()

    activity_df = get_activity()

    total_users = len(users_df)

    total_predictions = len(predictions_df)

    admin_count = (
        len(users_df[users_df["role"] == "admin"])
        if not users_df.empty else 0
    )

    average_confidence = (
        predictions_df["confidence"].mean()
        if not predictions_df.empty else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Users", total_users)

    col2.metric("Total Predictions", total_predictions)

    col3.metric("Administrators", admin_count)

    col4.metric(
        "Average Confidence",
        f"{average_confidence:.2f}%"
    )

    st.markdown("---")

    # CLASSIFICATION ANALYTICS

    st.subheader("📊 Waste Classification Statistics")

    if not predictions_df.empty:

        category_counts = (
            predictions_df["category"]
            .value_counts()
            .reset_index()
        )

        category_counts.columns = [
            "Category",
            "Predictions"
        ]

        fig = px.pie(
            category_counts,
            names="Category",
            values="Predictions",
            hole=0.45,
            title="Waste Category Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        bar_chart = px.bar(
            category_counts,
            x="Category",
            y="Predictions",
            title="Predictions by Category",
            color="Category"
        )

        st.plotly_chart(
            bar_chart,
            use_container_width=True
        )

    else:

        st.info("No predictions have been recorded yet.")

    st.markdown("---")

    # USER MANAGEMENT

    st.subheader("👥 User Management")

    if not users_df.empty:

        search = st.text_input(
            "🔍 Search User",
            placeholder="Enter username..."
        )

        filtered_users = users_df[
            users_df["username"].str.contains(
                search,
                case=False,
                na=False
            )
        ]

        st.dataframe(
            filtered_users,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### 🗑️ Delete User Account")

        normal_users = users_df[
            users_df["role"] == "user"
        ]

        if not normal_users.empty:

            user_options = {
                f"{row['username']} (ID: {row['id']})": int(row['id'])
                for _, row in normal_users.iterrows()
            }

            selected_user = st.selectbox(
                "Select account to delete",
                list(user_options.keys())
            )

            confirm_delete = st.checkbox(
                "I confirm that I want to delete this user account."
            )

            if st.button("🗑️ DELETE USER"):

                if confirm_delete:

                    success, message = delete_user(
                        user_options[selected_user]
                    )

                    if success:

                        st.success(message)

                        st.rerun()

                    else:

                        st.error(message)

                else:

                    st.warning(
                        "Please confirm before deleting."
                    )

        else:

            st.info("No normal user accounts available.")

    else:

        st.info("No registered users found.")

    st.markdown("---")

    # RECENT PREDICTIONS

    st.subheader("🕒 Recent Prediction Activity")

    if not predictions_df.empty:

        st.dataframe(
            predictions_df.head(20),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No recent prediction activity.")

    st.markdown("---")

    # USER ACTIVITY MONITORING

    st.subheader("📋 User Activity Monitoring")

    if not activity_df.empty:

        st.dataframe(
            activity_df.head(50),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No user activity recorded yet.")

    st.markdown("---")

    # EXPORT REPORTS

    st.subheader("📥 Export System Data")

    col1, col2, col3 = st.columns(3)

    with col1:

        if not users_df.empty:

            st.download_button(
                "Download Users CSV",
                users_df.to_csv(index=False),
                file_name="eco_vision_users.csv",
                mime="text/csv"
            )

    with col2:

        if not predictions_df.empty:

            st.download_button(
                "Download Predictions CSV",
                predictions_df.to_csv(index=False),
                file_name="eco_vision_predictions.csv",
                mime="text/csv"
            )

    with col3:

        if not activity_df.empty:

            st.download_button(
                "Download Activity CSV",
                activity_df.to_csv(index=False),
                file_name="eco_vision_activity.csv",
                mime="text/csv"
            )


# =====================================================
# USER DASHBOARD
# =====================================================

def user_dashboard(username):

    st.title("📊 My Dashboard")

    df = get_predictions(username)

    total_predictions = len(df)

    total_points = (
        int(df["eco_points"].sum())
        if not df.empty else 0
    )

    total_co2 = (
        float(df["co2_savings"].sum())
        if not df.empty else 0
    )

    average_confidence = (
        float(df["confidence"].mean())
        if not df.empty else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("My Predictions", total_predictions)

    col2.metric("My Eco Points", total_points)

    col3.metric(
        "Estimated CO₂ Savings",
        f"{total_co2:.3f} kg"
    )

    col4.metric(
        "Average Confidence",
        f"{average_confidence:.2f}%"
    )

    st.markdown("---")

    if not df.empty:

        st.subheader("📈 My Waste Classification Statistics")

        category_counts = (
            df["category"]
            .value_counts()
            .reset_index()
        )

        category_counts.columns = [
            "Category",
            "Count"
        ]

        fig = px.pie(
            category_counts,
            names="Category",
            values="Count",
            hole=0.45
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("🕒 My Recent Predictions")

        st.dataframe(
            df.head(10),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("You have not made any predictions yet.")


# =====================================================
# WASTE CLASSIFICATION
# =====================================================

def classification_page(username):

    st.title("🌱 AI Waste Classification")

    st.write(
        "Upload an image of waste and let our AI model "
        "identify its category."
    )

    if model is None:

        st.error(
            "Model file not found! "
            "Please place eco_vision_model.keras "
            "in the same folder as main.py."
        )

        return

    uploaded_file = st.file_uploader(
        "Upload Waste Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is None:

        st.info("Upload an image to start classification.")

        return

    try:

        image = Image.open(uploaded_file).convert("RGB")

    except Exception:

        st.error("Unable to read the uploaded image.")

        return

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Uploaded Image")

        st.image(
            image,
            use_container_width=True
        )

    with col2:

        st.subheader("AI Analysis")

        weight_grams = st.number_input(
            "Estimated waste weight (grams)",
            min_value=0.0,
            max_value=100000.0,
            value=100.0,
            step=10.0
        )

        if st.button(
            "🔍 ANALYZE WASTE",
            use_container_width=True
        ):

            resized_image = image.resize(IMAGE_SIZE)

            image_array = np.array(
                resized_image,
                dtype=np.float32
            )

            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            predictions = model.predict(
                image_array,
                verbose=0
            )

            probabilities = predictions[0]

            predicted_index = int(
                np.argmax(probabilities)
            )

            category = CLASS_NAMES[predicted_index]

            confidence = float(
                probabilities[predicted_index] * 100
            )

            weight_kg = weight_grams / 1000

            co2_savings = (
                weight_kg * CO2_FACTORS[category]
            )

            points = ECO_POINTS[category]

            save_prediction(
                username,
                uploaded_file.name,
                category,
                confidence,
                weight_grams,
                co2_savings,
                points
            )

            log_activity(
                username,
                "Waste Prediction",
                f"Predicted category: {category.upper()} | Confidence: {confidence:.2f}%"
            )

            st.session_state.last_prediction = {
                "category": category,
                "confidence": confidence,
                "co2_savings": co2_savings,
                "points": points,
                "probabilities": probabilities.tolist()
            }

            st.rerun()

    # CLASSIFICATION RESULT

    if "last_prediction" in st.session_state:

        result = st.session_state.last_prediction

        st.markdown("---")

        st.subheader("🎯 Classification Result")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Predicted Category",
            result["category"].upper()
        )

        col2.metric(
            "AI Confidence",
            f"{result['confidence']:.2f}%"
        )

        col3.metric(
            "Eco Points",
            result["points"]
        )

        st.progress(
            min(result["confidence"] / 100, 1.0)
        )

        st.success(
            f"AI identified this waste as {result['category'].upper()}."
        )

        # =================================================
        # DETAILED RECYCLING EXPLANATION
        # =================================================

        category = result["category"]

        guide = RECYCLING_GUIDE[category]

        st.markdown("---")

        st.subheader("♻️ How to Recycle This Waste")

        st.success(f"🌱 {guide['title']}")

        st.markdown("### 📋 Step-by-Step Recycling Process")

        for index, step in enumerate(
            guide["steps"],
            start=1
        ):

            st.markdown(f"**{index}.** {step}")

        st.markdown("### 🧹 Preparation Before Recycling")

        st.info(guide["preparation"])

        st.markdown("### 🌍 Environmental Benefits")

        st.success(guide["benefits"])

        st.markdown("### ⚠️ Important Disposal Information")

        st.warning(guide["disposal"])

        # =================================================
        # CLASSIFICATION PROBABILITIES
        # =================================================

        st.markdown("---")

        st.subheader("📊 Classification Probabilities")

        probability_df = pd.DataFrame({
            "Category": CLASS_NAMES,
            "Confidence": [
                value * 100
                for value in result["probabilities"]
            ]
        })

        fig = px.bar(
            probability_df,
            x="Category",
            y="Confidence",
            color="Category",
            range_y=[0, 100],
            title="AI Prediction Confidence"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "CO₂ savings are illustrative estimates based on "
            "the entered weight and configured category factors. "
            "They are not measured environmental savings."
        )


# =====================================================
# HISTORY PAGE
# =====================================================

def history_page(username):

    st.title("🗂️ My Prediction History")

    df = get_predictions(username)

    if df.empty:

        st.info("No prediction history available.")

        return

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "📥 Download My History",
        df.to_csv(index=False),
        file_name="my_eco_vision_history.csv",
        mime="text/csv"
    )


# =====================================================
# ENVIRONMENTAL IMPACT PAGE
# =====================================================

def environmental_page(username):

    st.title("🌍 Environmental Impact")

    df = get_predictions(username)

    if df.empty:

        st.info(
            "Make your first waste prediction to see "
            "your environmental statistics."
        )

        return

    total_weight = df["weight_grams"].sum() / 1000

    total_co2 = df["co2_savings"].sum()

    total_points = df["eco_points"].sum()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Waste Classified",
        f"{total_weight:.3f} kg"
    )

    col2.metric(
        "Estimated CO₂ Savings",
        f"{total_co2:.3f} kg"
    )

    col3.metric(
        "Total Eco Points",
        int(total_points)
    )

    st.markdown("---")

    st.subheader("🌱 Your Environmental Contribution")

    st.write(
        "Every correctly sorted item can support better waste "
        "management. Follow local recycling rules and use the "
        "recycling guide to dispose of materials responsibly."
    )

    st.caption(
        "CO₂ values are illustrative estimates, not verified "
        "measurements of emissions avoided."
    )


# =====================================================
# RECYCLING GUIDE PAGE
# =====================================================

def recycling_guide():

    st.title("♻️ Smart Recycling Guide")

    st.write(
        "Learn how to properly recycle different types "
        "of waste and contribute towards a cleaner environment."
    )

    st.markdown("---")

    for category in CLASS_NAMES:

        guide = RECYCLING_GUIDE[category]

        with st.expander(
            f"🌱 {guide['title']}",
            expanded=False
        ):

            st.markdown("### 📋 Recycling Steps")

            for index, step in enumerate(
                guide["steps"],
                start=1
            ):

                st.write(f"**{index}.** {step}")

            st.markdown("### 🧹 Preparation")

            st.info(guide["preparation"])

            st.markdown("### 🌍 Environmental Benefits")

            st.success(guide["benefits"])

            st.markdown("### ⚠️ Disposal Information")

            st.warning(guide["disposal"])

            st.markdown("---")

            st.write(
                f"🏆 Eco Points: {ECO_POINTS[category]}"
            )

            st.write(
                f"🌍 Illustrative CO₂ factor: "
                f"{CO2_FACTORS[category]} kg CO₂e per kg"
            )


# =====================================================
# SESSION STATE
# =====================================================

if "logged_in" not in st.session_state:

    st.session_state.logged_in = False

if "username" not in st.session_state:

    st.session_state.username = ""

if "role" not in st.session_state:

    st.session_state.role = ""


# =====================================================
# MAIN APPLICATION
# =====================================================

if not st.session_state.logged_in:

    authentication_page()

else:

    username = st.session_state.username

    role = st.session_state.role

    st.sidebar.title("🌱 ECO VISION AI")

    st.sidebar.success(
        f"Logged in as: {username}"
    )

    st.sidebar.write(
        f"Account Type: {role.upper()}"
    )

    if role == "admin":

        pages = [
            "🛡️ Admin Dashboard",
            "🌱 Waste Classification",
            "📊 My Dashboard",
            "🗂️ My History",
            "🌍 Environmental Impact",
            "♻️ Recycling Guide"
        ]

    else:

        pages = [
            "🏠 Home",
            "🌱 Waste Classification",
            "📊 My Dashboard",
            "🗂️ My History",
            "🌍 Environmental Impact",
            "♻️ Recycling Guide"
        ]

    selected_page = st.sidebar.radio(
        "Navigation",
        pages
    )

    if st.sidebar.button(
        "🚪 Logout",
        use_container_width=True
    ):

        log_activity(
            username,
            "Logout",
            "User logged out successfully"
        )

        st.session_state.logged_in = False

        st.session_state.username = ""

        st.session_state.role = ""

        if "last_prediction" in st.session_state:

            del st.session_state.last_prediction

        st.rerun()

    st.sidebar.markdown("---")

    st.sidebar.caption(
        "AI-Powered Smart Waste Classification"
    )

    if selected_page == "🛡️ Admin Dashboard":

        admin_dashboard()

    elif selected_page == "🏠 Home":

        st.title("🌱 Welcome to ECO VISION AI")

        st.write(
            "An AI-powered platform for smarter waste "
            "classification and responsible recycling."
        )

        st.info(
            "Select Waste Classification from the sidebar "
            "to analyze a waste image."
        )

    elif selected_page == "🌱 Waste Classification":

        classification_page(username)

    elif selected_page == "📊 My Dashboard":

        user_dashboard(username)

    elif selected_page == "🗂️ My History":

        history_page(username)

    elif selected_page == "🌍 Environmental Impact":

        environmental_page(username)

    elif selected_page == "♻️ Recycling Guide":

        recycling_guide()


# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    "<h2 style='color:#39ff88; text-align:center;'>🌱 ECO VISION AI</h2>"
    "<p style='color:#a7c9b5; text-align:center;'>"
    "Building a Cleaner and Greener Future with Artificial Intelligence."
    "</p>"
    "<p style='color:#a7c9b5; text-align:center;'>"
    "Powered by TensorFlow, Streamlit, SQLite and Plotly."
    "</p>"
    "<h4 style='color:#39ff88; text-align:center;'>"
    "♻️ Reduce • Reuse • Recycle"
    "</h4>",
    unsafe_allow_html=True
)