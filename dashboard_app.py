#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Streamlit Dashboard for Heart Disease Prediction Results
Run:
  streamlit run dashboard_app.py -- --preds outputs/predictions_csv --metrics outputs/metrics_csv
"""
import argparse
import glob
import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from sklearn.metrics import roc_curve, auc, confusion_matrix


def read_single_csv_dir(path_dir):
    # Read the single part-* (or metrics.csv) file Spark/Python wrote
    matches = glob.glob(os.path.join(path_dir, "*.csv"))
    if not matches:
        raise FileNotFoundError(f"No CSV files found under: {path_dir}")
    # Prefer a file explicitly named metrics.csv if present
    metrics_named = [m for m in matches if os.path.basename(m).lower() == "metrics.csv"]
    if metrics_named:
        return pd.read_csv(metrics_named[0])
    return pd.read_csv(matches[0])


def main(args):
    st.set_page_config(page_title="Heart Disease Dashboard", layout="wide")
    st.title("❤️ Heart Disease Prediction — Dashboard")

    # Load data
    metrics = read_single_csv_dir(args.metrics)
    preds = read_single_csv_dir(args.preds)
    preds["actual"] = preds["actual"].astype(int)
    preds["predicted"] = preds["predicted"].astype(int)

    # KPI Cards
    accuracy = float(metrics["accuracy"].iloc[0])
    f1 = float(metrics["f1"].iloc[0])
    roc_auc_val = float(metrics["roc_auc"].iloc[0])

    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("Accuracy", f"{accuracy:.3f}")
    kpi2.metric("F1-score", f"{f1:.3f}")
    kpi3.metric("ROC-AUC", f"{roc_auc_val:.3f}")

    st.markdown("---")

    # Confusion Matrix
    cm = confusion_matrix(preds["actual"], preds["predicted"], labels=[0, 1])
    fig_cm = go.Figure(data=go.Heatmap(
        z=cm,
        x=["Pred 0", "Pred 1"],
        y=["Actual 0", "Actual 1"],
        text=cm,
        texttemplate="%{text}",
        showscale=True
    ))
    fig_cm.update_layout(title="Confusion Matrix (Counts)")
    st.subheader("Confusion Matrix")
    st.plotly_chart(fig_cm, use_container_width=True)

    # ROC Curve (from predicted probabilities)
    y_true = preds["actual"].values
    y_score = preds["prob_1"].values if "prob_1" in preds.columns else (preds["predicted"].values * 1.0)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc_comp = auc(fpr, tpr)

    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC curve (AUC={roc_auc_comp:.3f})"))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance"))
    fig_roc.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    st.subheader("ROC Curve")
    st.plotly_chart(fig_roc, use_container_width=True)

    # Prediction breakdown
    st.subheader("Prediction Breakdown")
    col1, col2 = st.columns(2)
    with col1:
        by_actual = preds.groupby("actual")["predicted"].value_counts().unstack(fill_value=0)
        st.write("Counts by Actual → Predicted")
        st.dataframe(by_actual)
    with col2:
        st.write("Sample Predictions")
        st.dataframe(preds.head(20))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--preds", type=str, default="outputs/predictions_csv", help="Directory of predictions CSV written by Spark")
    parser.add_argument("--metrics", type=str, default="outputs/metrics_csv", help="Directory of metrics CSV written by Python/Spark")
    args = parser.parse_args()
    main(args)
