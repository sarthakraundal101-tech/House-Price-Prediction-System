import streamlit as st
import joblib
import numpy as np
from io import BytesIO

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


# ======================
# LOAD MODEL
# ======================

model_data = joblib.load("model.pkl")

model = model_data["model"]
r2_score = model_data["r2_score"]
mae = model_data["mae"]
rmse = model_data["rmse"]


# ======================
# PAGE
# ======================

st.set_page_config(
    page_title="SARTHAK'S House Price Prediction System",
    page_icon="🏠",
    layout="centered"
)


# ======================
# UI STYLE
# ======================

st.markdown("""
<style>

.stApp{
background:linear-gradient(135deg,#f8f7f3,#ffffff);
}


h1{
color:#8B6508 !important;
font-size:40px !important;
text-align:center;
}


h2,h3{
text-align:center;
}


.card{

background:white;

padding:25px;

border-radius:20px;

border:1px solid #D4AF37;

box-shadow:0px 8px 20px rgba(0,0,0,0.12);

}


.stButton button{

background:linear-gradient(
90deg,#D4AF37,#B8860B
);

color:white;

font-size:18px;

font-weight:bold;

border-radius:15px;

height:50px;

width:100%;

}


div[data-testid="metric-container"]{

background:white;

padding:15px;

border-radius:15px;

border:1px solid #D4AF37;

}


.result{

font-size:35px;

font-weight:bold;

color:#B8860B;

text-align:center;

}

</style>
""",unsafe_allow_html=True)



# ======================
# TITLE
# ======================

st.title("🏠 SARTHAK'S House Price Prediction System")

st.write(
"Enter house details to estimate property value."
)



# ======================
# INPUT
# ======================

st.markdown(
"<div class='card'>",
unsafe_allow_html=True
)


location = st.selectbox(
"📍 Location",
[
"Mumbai",
"Pune",
"Delhi",
"Bangalore",
"Hyderabad",
"Chennai",
"Kolkata",
"Aurangabad",
"Nashik",
"Nagpur",
"Other"
]
)


bedrooms = st.number_input(
"🛏 Bedrooms",
1,10,3
)


bathrooms = st.number_input(
"🚿 Bathrooms",
1,10,2
)


sqft = st.number_input(
"📐 Area sqft",
500,10000,1500
)


st.markdown(
"</div>",
unsafe_allow_html=True
)



# ======================
# PREDICT
# ======================

if st.button("🏠 Predict Price"):


    data=np.array(
        [[bedrooms,bathrooms,sqft]]
    )


    prediction=model.predict(data)


    price=prediction[0]*86


    exact=f"₹ {price:,.0f}"


    if price>=10000000:
        show=f"₹ {price/10000000:.2f} Crore"
    else:
        show=f"₹ {price/100000:.2f} Lakh"



    st.success("Prediction Successful")


    st.subheader("🏠 House Summary")


    st.write(f"📍 Location : {location}")
    st.write(f"🛏 Bedrooms : {bedrooms}")
    st.write(f"🚿 Bathrooms : {bathrooms}")
    st.write(f"📐 Area : {sqft} sqft")



    st.markdown(
f"""

<div class="card">

<h3>Estimated Price</h3>

<div class="result">

{show}

</div>

<h4 style="text-align:center">

Exact : {exact}

</h4>

</div>

""",
unsafe_allow_html=True
)



    # ======================
    # PDF
    # ======================


    pdf_file=BytesIO()


    pdf=canvas.Canvas(
        pdf_file,
        pagesize=letter
    )


    pdf.drawString(
        50,750,
        "SARTHAK'S House Price Prediction System"
    )


    pdf.drawString(
        50,700,
        f"Location : {location}"
    )


    pdf.drawString(
        50,670,
        f"Bedrooms : {bedrooms}"
    )


    pdf.drawString(
        50,640,
        f"Bathrooms : {bathrooms}"
    )


    pdf.drawString(
        50,610,
        f"Area : {sqft}"
    )


    pdf.drawString(
        50,570,
        f"Price : {exact}"
    )


    pdf.save()


    pdf_file.seek(0)


    st.download_button(
        "📄 Download PDF Report",
        pdf_file,
        "House_Price_Report.pdf",
        "application/pdf"
    )



# ======================
# MODEL PERFORMANCE
# ======================

st.subheader("📈 Model Performance")


c1,c2,c3=st.columns(3)


c1.metric(
"R² Score",
round(r2_score,4)
)


c2.metric(
"MAE",
f"{mae:,.0f}"
)


c3.metric(
"RMSE",
f"{rmse:,.0f}"
)



# ======================
# FOOTER
# ======================

st.markdown("""
<hr>

<div style="text-align:center;color:#555">

🏠 <b>SARTHAK'S House Price Prediction System</b><br>

Developed by <b>Sarthak Raundal</b>

</div>

""",unsafe_allow_html=True)