import re

import numpy as np
import pandas as pd


RAW_COLUMNS = (
    "name", "year", "km_driven", "fuel", "seller_type", "transmission",
    "owner", "mileage", "engine", "max_power", "torque", "seats",
)


def extract_brand(names):
    """Оставляет первое слово полного названия, как в задании 20."""
    return names.astype("string").str.split(n=1).str[0].astype(object).fillna(np.nan)


def parse_torque(value):
    """Возвращает момент в Н·м и верхние обороты из записи исходного CSV."""
    if pd.isna(value) or not str(value).strip():
        return np.nan, np.nan

    text = str(value).lower().strip().replace(",", "")
    if set(re.findall(r"[a-zа-яё]+", text)) - {"nm", "kgm", "at", "rpm"}:
        raise ValueError(f"Неизвестный формат torque: {value!r}")

    parts = re.split(r"@|\bat\b|/", text, maxsplit=1)
    number = re.match(r"\d+(?:\.\d+)?", parts[0])
    if number is None:
        raise ValueError(f"Не удалось прочитать torque: {value!r}")
    torque = float(number.group())
    if "kgm" in text and "nm" not in parts[0]:
        torque *= 9.80665

    if len(parts) == 1:
        return torque, np.nan
    rpm_text = parts[1]
    rpm = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", rpm_text)]
    if not rpm:
        raise ValueError(f"Не удалось прочитать обороты: {value!r}")
    if "+/-" in rpm_text or "±" in rpm_text:
        if len(rpm) != 2:
            raise ValueError(f"Не удалось прочитать допуск оборотов: {value!r}")
        return torque, rpm[0] + rpm[1]
    return torque, max(rpm)


def clean_car_specs(df):
    """Разбирает исходные единицы измерения, сохраняя пропуски для пайплайна."""
    result = df.copy()
    units = {"mileage": ("kmpl", "km/kg"), "engine": ("cc",), "max_power": ("bhp",)}
    for column, allowed_units in units.items():
        values = result[column].astype("string").str.strip().str.lower()
        parts = values.str.extract(r"^(\d+(?:\.\d+)?)\s*(.*?)$")
        bad_unit = parts[0].notna() & ~parts[1].isin(("", *allowed_units))
        if bad_unit.any():
            example = result.loc[bad_unit, column].iloc[0]
            raise ValueError(f"Неизвестная единица измерения {column}: {example!r}")
        result[column] = pd.to_numeric(parts[0], errors="coerce").astype(float)

    pairs = result["torque"].map(parse_torque)
    columns = ["torque", "max_torque_rpm"]
    result[columns] = pd.DataFrame(
        pairs.tolist(), columns=columns, index=result.index, dtype=float
    )
    return result


def prepare_raw_cars(raw):
    """Готовит 13 входов модели из 12 исходных полей. Дополнительные поля игнорируются."""
    missing = [column for column in RAW_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"В таблице не хватает столбцов: {', '.join(missing)}")

    cars = clean_car_specs(raw.loc[:, list(RAW_COLUMNS)])
    cars["name"] = extract_brand(cars["name"])
    for column in ("year", "km_driven", "seats"):
        cars[column] = pd.to_numeric(cars[column], errors="raise")
    return cars
