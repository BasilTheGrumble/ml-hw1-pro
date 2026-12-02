import pickle
from io import BytesIO
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from car_preprocessing import RAW_COLUMNS, prepare_raw_cars


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"


@st.cache_resource
def load_model():
    with (ROOT / "car_price_model.pickle").open("rb") as file:
        return pickle.load(file)


def show_predictions(model):
    uploaded = st.file_uploader("Загрузите CSV с объявлениями", type="csv")
    example = (ASSETS / "example_cars.csv").read_bytes()
    st.download_button("Скачать пример CSV", example, "example_cars.csv", "text/csv")
    with st.expander("Какие столбцы нужны"):
        st.write("Используйте исходные названия столбцов и разделитель-запятую. "
                 "Можно оставить единицы измерения и пустые числовые значения. "
                 "Цена продажи для прогноза необязательна.")
        st.code(", ".join(RAW_COLUMNS), language=None)

    if uploaded is None:
        st.caption("Показан прогноз для трёх автомобилей из примера.")
    source = example if uploaded is None else uploaded.getvalue()
    try:
        cars = pd.read_csv(BytesIO(source), encoding="utf-8-sig")
        if cars.empty:
            st.info("В CSV есть заголовок, но нет строк с автомобилями.")
            return
        prices = model.predict(prepare_raw_cars(cars))
    except UnicodeDecodeError:
        st.error("Не удалось прочитать текст. Сохраните CSV в кодировке UTF-8.")
        return
    except pd.errors.EmptyDataError:
        st.error("Файл пуст. Загрузите CSV с заголовком и хотя бы одним объявлением.")
        return
    except (ValueError, TypeError) as error:
        st.error(f"Не удалось обработать CSV. {error}")
        return

    result = cars.assign(predicted_price=prices)
    st.subheader("Прогнозы")
    st.dataframe(
        result[["name", "year", "predicted_price"]],
        column_config={
            "name": "Автомобиль",
            "year": "Год выпуска",
            "predicted_price": st.column_config.NumberColumn("Прогноз цены", format="%.0f"),
        },
        hide_index=True,
        width="stretch",
    )
    st.download_button(
        "Скачать CSV с прогнозами",
        result.to_csv(index=False).encode("utf-8-sig"),
        "car_price_predictions.csv",
        "text/csv",
    )


def show_eda():
    st.subheader("Мощность и тип коробки передач")
    st.caption("В обучающей выборке медианная мощность — 126,20 bhp у машин "
               "с автоматической коробкой и 81,83 bhp у машин с механической.")
    st.image(str(ASSETS / "power_by_transmission.png"))
    st.subheader("Корреляции числовых признаков")
    st.caption("Среди числовых признаков сильнее всего с ценой связана максимальная "
               "мощность двигателя. Коэффициент Пирсона равен 0,69.")
    st.image(str(ASSETS / "pearson_train.png"))


def show_coefficients(model):
    weights = pd.DataFrame({
        "Признак": model[:-1].get_feature_names_out(),
        "Коэффициент": model.named_steps["model"].coef_,
    }).sort_values("Коэффициент", key=abs, ascending=False)
    st.subheader("Коэффициенты Ridge")
    st.caption("Знак показывает направление вклада в прогноз при прочих равных. "
               "Числовые признаки масштабированы, а категории представлены индикаторами, "
               "поэтому их коэффициенты относятся к разным шкалам.")
    n = st.slider("Число признаков на графике", 1, len(weights), 12)
    largest = weights.head(n)
    chart = alt.Chart(largest).mark_bar().encode(
        x=alt.X("Коэффициент:Q", title="Коэффициент в единицах цены"),
        y=alt.Y("Признак:N", sort=largest["Признак"].tolist(), title=None),
        color=alt.condition(
            alt.datum["Коэффициент"] >= 0, alt.value("#247969"), alt.value("#b95836")
        ),
        tooltip=["Признак:N", alt.Tooltip("Коэффициент:Q", format=",.1f")],
    )
    st.altair_chart(chart.properties(height=max(200, 23 * n)), width="stretch")
    with st.expander("Все коэффициенты модели"):
        st.dataframe(weights, hide_index=True, width="stretch")


st.set_page_config(page_title="Оценка стоимости автомобиля")
st.title("Оценка стоимости автомобиля")
model = load_model()
predict_tab, eda_tab, weights_tab = st.tabs(["Прогноз по CSV", "Анализ данных", "Коэффициенты"])
with predict_tab:
    show_predictions(model)
with eda_tab:
    show_eda()
with weights_tab:
    show_coefficients(model)
