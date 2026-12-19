"""Deterministic checkout-time features; no dataset-fitted statistics here."""
import pandas as pd

def add_features(frame):
    x = frame.copy()
    if "order_hour" in x:
        x["peak_hour"] = x.order_hour.isin([7, 8, 9, 12, 13, 18, 19, 20, 21]).astype("int8")
        x["time_of_day"] = pd.cut(x.order_hour, [-1, 5, 10, 15, 20, 24], labels=["night", "morning", "midday", "evening", "late"], right=False).astype("object")
    if "weekday" in x:
        x["weekend"] = x.weekday.isin(["Sat", "Sun"]).astype("int8")
    if {"traffic", "weather"}.issubset(x.columns):
        x["traffic_weather"] = x.traffic.fillna("Missing").astype(str) + "_" + x.weather.fillna("Missing").astype(str)
    if "distance_km" in x:
        x["distance_band"] = pd.cut(x.distance_km, [-float("inf"), 2, 5, 10, float("inf")], labels=["short", "medium", "long", "very_long"]).astype("object")
    return x
