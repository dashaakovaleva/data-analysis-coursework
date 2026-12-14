# Приложение Streamlit для прогноза стоимости земельного участка.
# Запуск: streamlit run src/linear_regression_app.py
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

FEATURES = ["area_sotka", "distance_km", "electricity"]


@st.cache_resource
def train_model():
    # Те же данные, генератор и разбиение, что в pz3_linear_regression.ipynb.
    rng = np.random.default_rng(42)
    n_objects = 500
    area = rng.uniform(5., 25., n_objects)
    distance = rng.uniform(5., 50., n_objects)
    electricity = rng.integers(0, 2, n_objects)
    X = pd.DataFrame({
        "area_sotka": area,
        "distance_km": distance,
        "electricity": electricity,
    })
    y = pd.Series(
        1.5 + 0.18 * area - 0.025 * distance + 0.4 * electricity
        + rng.normal(0., 0.25, n_objects),
        name="price_mln",
    )
    train_idx, hold_idx = train_test_split(
        np.arange(n_objects), test_size=0.4, random_state=42
    )
    val_idx, _ = train_test_split(hold_idx, test_size=0.5, random_state=42)
    dev_idx = np.concatenate([train_idx, val_idx])
    return LinearRegression().fit(X.iloc[dev_idx][FEATURES], y.iloc[dev_idx])


st.title("Стоимость земельного участка")
st.write(
    "Учебная модель линейной регрессии: площадь, расстояние до города "
    "и наличие электричества."
)

model = train_model()
area = st.slider("Площадь, соток", 5.0, 25.0, 12.0, 0.5)
distance = st.slider("Расстояние до города, км", 5.0, 50.0, 20.0, 1.0)
electricity = st.selectbox("Электричество", ["нет", "есть"])
flag = 1 if electricity == "есть" else 0

row = pd.DataFrame({
    "area_sotka": [area],
    "distance_km": [distance],
    "electricity": [flag],
})
price = model.predict(row[FEATURES])[0]

st.metric("Прогноз стоимости", f"{price:.3f} млн руб.")
st.write(f"Это примерно {price * 1000:.0f} тыс. руб.")

grid = pd.DataFrame({
    "area_sotka": np.linspace(5, 25, 81),
    "distance_km": distance,
    "electricity": flag,
})
grid["price"] = model.predict(grid[FEATURES])
st.line_chart(grid.set_index("area_sotka")["price"])
st.caption("Данные синтетические, приложение сделано для учебного примера.")
