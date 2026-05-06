import streamlit as st
import pandas as pd
import numpy as np
import pickle

# إعدادات الصفحة
st.set_page_config(page_title="Pizza Sales Predictor", page_icon="🍕", layout="centered")

# تحميل النموذج والملحقات
@st.cache_resource
def load_model():
    with open('pizza_profit_model.pkl', 'rb') as f:
        return pickle.load(f)

assets = load_model()
model = assets['model']
encoder = assets['encoder']
features_columns = assets['features_columns']

# واجهة المستخدم
st.title("🍕 نظام التنبؤ بإجمالي قيمة الطلب (Revenue Predictor)")
st.write("أدخل تفاصيل الطلب أدناه لحساب القيمة المتوقعة تلقائياً باستخدام الذكاء الاصطناعي.")

st.markdown("---")

# تقسيم المدخلات في أعمدة لشكل جمالي
col1, col2 = st.columns(2)

with col1:
    quantity = st.number_input("الكمية المطلوبة (Quantity)", min_value=1, max_value=20, value=1, step=1)
    unit_price = st.number_input("سعر الحبة الواحدة (Unit Price) $", min_value=1.0, max_value=100.0, value=15.0, step=0.5)
    pizza_size = st.selectbox("حجم البيتزا (Size)", ['S', 'M', 'L', 'XL', 'XXL'])

with col2:
    pizza_category = st.selectbox("تصنيف البيتزا (Category)", ['Classic', 'Veggie', 'Supreme', 'Chicken'])
    order_time = st.slider("ساعة الطلب (Hour of Day)", min_value=0, max_value=23, value=12)
    # اختيار الشهر واليوم
    month = st.slider("الشهر (Month)", min_value=1, max_value=12, value=5)
    day_of_week = st.selectbox("يوم الأسبوع", 
                               options=[0, 1, 2, 3, 4, 5, 6], 
                               format_func=lambda x: ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"][x])

# زر التنبؤ
if st.button("🔮 احسب القيمة المتوقعة للطلب", use_container_width=True):
    # تجهيز البيانات المدخلة في DataFrame
    input_data = pd.DataFrame([{
        'quantity': quantity,
        'unit_price': unit_price,
        'month': month,
        'day_of_week': day_of_week,
        'order_time': order_time,
        'pizza_size': pizza_size,
        'pizza_category': pizza_category
    }])
    
    # معالجة المدخلات النصية باستخدام الـ Encoder المحفوظ
    categorical_cols = ['pizza_size', 'pizza_category']
    encoded_input = encoder.transform(input_data[categorical_cols])
    encoded_df = pd.DataFrame(encoded_input, columns=encoder.get_feature_names_out(categorical_cols))
    
    # دمج الميزات كلها
    final_input = pd.concat([input_data.drop(columns=categorical_cols).reset_index(drop=True), encoded_df], axis=1)
    
    # التأكد من مطابقة الأعمدة تماماً للنموذج الأصلي وتعبئة الفراغات إن وجدت بـ 0
    final_input = final_input.reindex(columns=features_columns, fill_value=0)
    
    # التنبؤ
    prediction = model.predict(final_input)[0]
    
    # عرض النتيجة
    st.success(f"### 💰 إجمالي السعر المتوقع: ${prediction:.2f}")