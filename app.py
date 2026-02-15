import streamlit as st
import cv2
import numpy as np
import easyocr
import pandas as pd
import re
import google.generativeai as genai
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="Smart Receipt Analyzer", layout="wide")
st.title("🧾 AI Smart Receipt Analyzer")
st.markdown("""
Upload a receipt image and get:
- Automatic item extraction
- Expense categorization
- Interactive charts
- Personalized AI budgeting advice
""")

os.environ["GEMINI_API_KEY"] = "AIzaSyBNsTzHTNy7rvdsu9SgHcxyN8lDF844KpE"
genai.configure(api_key=os.environ["GEMINI_API_KEY"])

uploaded_file = st.file_uploader("Upload your receipt", type=["jpg", "jpeg", "png"])

if uploaded_file:

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Uploaded Receipt", use_column_width=True)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)

    reader = easyocr.Reader(['en'])
    results = reader.readtext(thresh)

    ocr_text = "\n".join([r[1] for r in results])
    st.subheader("📄 Extracted Text")
    st.text_area("OCR Result", ocr_text, height=200)

    def clean_text(text):
        text = text.replace("O", "0").replace("l", "1")
        text = re.sub(r'[^\w\s.\-]', '', text)
        return text

    def parse_receipt(text):
        text = clean_text(text)
        items = []
        total = None
        lines = text.split("\n")
        for line in lines:
            if "total" in line.lower():
                match = re.search(r'(\d+\.\d+|\d+)', line)
                if match:
                    total = float(match.group(1))
            match = re.search(r'(.+?)\s+(\d+)?\s*(\d+\.\d+|\d+)$', line)
            if match:
                name = match.group(1).strip()
                quantity = int(match.group(2)) if match.group(2) else 1
                price = float(match.group(3))
                items.append({"name": name, "quantity": quantity, "price": price})
        return items, total

    items, receipt_total = parse_receipt(ocr_text)

    def categorize(name):
        name = name.lower()
        if any(word in name for word in ["milk", "cheese", "butter", "yogurt"]):
            return "Dairy"
        elif any(word in name for word in ["chicken", "beef", "mutton"]):
            return "Meat"
        elif any(word in name for word in ["bread", "cake", "bun"]):
            return "Bakery"
        elif any(word in name for word in ["chips", "cola", "chocolate"]):
            return "Snacks"
        else:
            return "Other"

    for item in items:
        item["category"] = categorize(item["name"])

    df = pd.DataFrame(items)
    st.subheader("🛒 Parsed Items")
    st.dataframe(df, height=300)

 
    total_spent = sum([i["price"] for i in items])
    category_totals = df.groupby("category")["price"].sum().to_dict()
    percentages = {k: round(v/total_spent*100,2) for k,v in category_totals.items()}

    st.subheader("📊 Spending Breakdown")
    fig, ax = plt.subplots(1,2, figsize=(12,4))
    # Bar chart
    ax[0].bar(category_totals.keys(), category_totals.values(), color='skyblue')
    ax[0].set_title("Category Totals")
    ax[0].set_ylabel("Amount")
    # Pie chart
    ax[1].pie(category_totals.values(), labels=category_totals.keys(), autopct='%1.1f%%')
    ax[1].set_title("Spending Distribution")
    st.pyplot(fig)

    avg_price = df["price"].mean() if not df.empty else 0
    anomalies = df[df["price"] > avg_price*2]["name"].tolist()
    if anomalies:
        st.warning(f"⚠️ High price anomalies detected: {', '.join(anomalies)}")

    score = 100
    for pct in percentages.values():
        if pct > 50:
            score -= 15
    if anomalies:
        score -= 10
    score = max(score, 0)
    st.info(f"💰 Financial Health Score: {score}/100")

    st.subheader("AI Budgeting Advice")
    try:
        model = genai.GenerativeModel("gemini-2.5-flash") 
        prompt = f"""
You are a smart financial advisor AI.

Analyze this receipt data:

Items: {items}
Category Totals: {category_totals}
Percentages: {percentages}
Anomalies: {anomalies}
Financial Score: {score}

Provide your advice in the following format:

1. Overspending insights
2. 3 practical savings tips
3. Long-term budgeting strategy
4. Encouraging message
"""
        response = model.generate_content(prompt)
        st.success(response.text)

    except Exception as e:
        st.error(f"⚠️ LLM request failed: {e}")