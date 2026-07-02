import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Salary Prediction",
    page_icon="💼",
    layout="centered"
)

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>

/* Background */
.stApp{
    background: linear-gradient(to right,#8EC5FC,#E0C3FC);
}

/* Main Title */
h1{
    color:#4A148C;
    text-align:center;
    font-size:45px;
}

/* Text */
p{
    color:#263238;
    font-size:18px;
}

/* Button */
.stButton>button{
    background-color:#6A1B9A;
    color:white;
    width:100%;
    height:55px;
    border-radius:12px;
    font-size:20px;
    border:none;
}

.stButton>button:hover{
    background-color:#00897B;
    color:white;
}

/* Result Box */
.result{
    background:#FFFFFF;
    color:#00695C;
    padding:25px;
    border-radius:15px;
    text-align:center;
    font-size:30px;
    font-weight:bold;
    box-shadow:0px 5px 15px rgba(0,0,0,0.3);
}

/* Input Box */
[data-baseweb="input"]{
    border-radius:10px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Title
# -----------------------------
st.title("💼 Salary Prediction System")

st.write(
    "Enter the employee's years of experience to predict the estimated salary."
)

st.divider()

# -----------------------------
# Load Dataset
# -----------------------------
try:
    df = pd.read_csv("Salary_Data.csv")
except:
    st.error("❌ Salary_Data.csv not found.")
    st.stop()

# -----------------------------
# Train Model
# -----------------------------
X = df.iloc[:,0].values.reshape(-1,1)
y = df.iloc[:,1].values

model = LinearRegression()
model.fit(X,y)

# -----------------------------
# Dataset
# -----------------------------
with st.expander("📊 View Dataset"):
    st.dataframe(df,use_container_width=True)

# -----------------------------
# User Input
# -----------------------------
experience = st.number_input(
    "👨‍💼 Years of Experience",
    min_value=0.0,
    max_value=50.0,
    value=5.0,
    step=0.5
)

# -----------------------------
# Prediction
# -----------------------------
if st.button("💰 Predict Salary"):

    salary = model.predict([[experience]])[0]

    st.markdown(
        f"""
        <div class="result">
            💵 Predicted Salary<br><br>
            ₹ {salary:,.2f}
        </div>
        """,
        unsafe_allow_html=True
    )

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.markdown(
    "<center><h5 style='color:#4A148C;'>Developed with ❤️ using Streamlit</h5></center>",
    unsafe_allow_html=True
)