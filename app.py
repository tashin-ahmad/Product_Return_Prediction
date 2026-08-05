# ==============================
# Product Return Prediction System
# Upgraded UI/UX (Logic Unchanged)
# ==============================

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="📦 Product Return Prediction", page_icon="📦", layout="wide")

st.markdown("""
<style>
.main {padding-top:1rem;}
[data-testid="metric-container"]{
    border:1px solid #ddd;
    border-radius:15px;
    padding:15px;
    box-shadow:0 4px 12px rgba(0,0,0,.08);
}
div.stButton>button{
    width:100%;
    height:50px;
    border-radius:10px;
    font-size:18px;
}
</style>
""", unsafe_allow_html=True)

st.title("📦 Product Return Prediction System")
st.caption("Machine Learning Project using Decision Tree Classifier")
st.divider()

df = pd.read_csv("product.csv")

X = df[["Product_Price","Delivery_Days","Customer_Rating","Purchase_Count"]]
y = df["Return_Status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred)

c1,c2,c3,c4 = st.columns(4)
c1.metric("🎯 Accuracy",f"{accuracy*100:.2f}%")
c2.metric("📄 Records",len(df))
c3.metric("📊 Features",X.shape[1])
c4.metric("🔁 Returns",int(df["Return_Status"].sum()))

fig = go.Figure(go.Indicator(
    mode="gauge+number",
    value=accuracy*100,
    title={"text":"Model Accuracy"},
    gauge={"axis":{"range":[0,100]}}
))
st.plotly_chart(fig,use_container_width=True)

left,right = st.columns(2)

with left:
    fig = px.pie(df,names="Return_Status",title="Return Distribution")
    st.plotly_chart(fig,use_container_width=True)

    fig = px.histogram(df,x="Product_Price",nbins=20,title="Product Price Distribution")
    st.plotly_chart(fig,use_container_width=True)

    fig = px.scatter(df,x="Product_Price",y="Purchase_Count",
                     color="Return_Status",size="Customer_Rating",
                     title="Price vs Purchase Count")
    st.plotly_chart(fig,use_container_width=True)

with right:
    fig = px.box(df,x="Return_Status",y="Delivery_Days",
                 color="Return_Status",
                 title="Delivery Days vs Return")
    st.plotly_chart(fig,use_container_width=True)

    rating_df=df.groupby("Customer_Rating").size().reset_index(name="Count")
    fig=px.bar(rating_df,x="Customer_Rating",y="Count",
               color="Count",title="Rating Distribution")
    st.plotly_chart(fig,use_container_width=True)

    corr=df.corr(numeric_only=True)
    fig=ff.create_annotated_heatmap(
        z=corr.values,
        x=list(corr.columns),
        y=list(corr.index),
        colorscale="Viridis")
    st.plotly_chart(fig,use_container_width=True)

st.sidebar.header("📝 Product Details")
price=st.sidebar.number_input("💰 Product Price",500,10000,2500,100)
days=st.sidebar.slider("🚚 Delivery Days",1,15,5)
rating=st.sidebar.slider("⭐ Customer Rating",1,5,4)
purchase=st.sidebar.number_input("🛒 Purchase Count",1,20,5)

if st.sidebar.button("🔮 Predict Return"):
    result=model.predict([[price,days,rating,purchase]])[0]

    a,b=st.columns([2,1])
    with a:
        st.subheader("Prediction")
        if result==1:
            st.error("🔁 Product is likely to be Returned")
            st.warning("""
Possible Reasons:
- Delivery time is high
- Purchase frequency is low
- Customer behavior indicates return
""")
        else:
            st.success("✅ Product is unlikely to be Returned")
            st.info("""
Reasons:
- Good customer rating
- Fast delivery
- Frequent purchases
""")
    with b:
        st.subheader("Entered Details")
        st.write(f"**Price:** ₹{price:,}")
        st.write(f"**Delivery Days:** {days}")
        st.write(f"**Rating:** {rating} ⭐")
        st.write(f"**Purchase Count:** {purchase}")

st.divider()

importance=pd.DataFrame({
    "Feature":X.columns,
    "Importance":model.feature_importances_
}).sort_values("Importance")

fig=px.bar(
    importance,
    x="Importance",
    y="Feature",
    orientation="h",
    color="Importance",
    title="Feature Importance")
st.plotly_chart(fig,use_container_width=True)

tab1,tab2,tab3,tab4=st.tabs(
    ["📄 Dataset","📊 Statistics","🧹 Missing Values","ℹ Project"])

with tab1:
    st.dataframe(df,use_container_width=True)

with tab2:
    st.dataframe(df.describe(),use_container_width=True)

with tab3:
    st.dataframe(df.isnull().sum().to_frame("Missing"))

with tab4:
    st.markdown("""
### Algorithm
- Decision Tree Classifier

### Input Features
- Product Price
- Delivery Days
- Customer Rating
- Purchase Count

### Output
- Returned
- Not Returned
""")

csv=df.to_csv(index=False)
st.download_button(
    "⬇ Download Dataset",
    csv,
    "product1.csv",
    "text/csv",
    use_container_width=True
)

st.caption("Developed by Tashin Ahmad")
