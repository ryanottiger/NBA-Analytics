
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="rottiger",
    page_icon="🏀",
    layout="wide"
)

st.title("2026-27 Ottiger NBA Rankings")
st.caption("2026–27 NBA Advanced Ratings & Predictive Analytics")

data = pd.read_csv("nba_rankings.csv")

st.subheader("NBA Team Rankings")

columns = [
    "Rank", "TEAM_NAME", "Record",
    "AdjNet", "AdjO", "AdjD",
    "Pace", "Luck", "SOS"
]

table = data[columns].copy()

table = table.rename(columns={
    "TEAM_NAME": "Team"
})

table["Luck"] = table["Luck"] * 100

st.dataframe(
    table.style.format({
        "AdjNet": "{:+.2f}",
        "AdjO": "{:.2f}",
        "AdjD": "{:.2f}",
        "Pace": "{:.2f}",
        "Luck": "{:+.1f}%",
        "SOS": "{:+.2f}"
    }).background_gradient(
        cmap="RdYlGn",
        subset=["AdjNet", "AdjO", "SOS"]
    ).background_gradient(
        cmap="RdYlGn_r",
        subset=["AdjD"]
    ),
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Rankings are based on opponent-adjusted "
    "offensive and defensive efficiency."
)

st.subheader("Model Performance")

performance = pd.read_csv(
    "nba_model_performance.csv"
)

st.dataframe(
    performance.style.format({
        "Accuracy": "{:.2%}",
        "MAE": "{:.2f}",
        "RMSE": "{:.2f}"
    }),
    use_container_width=True,
    hide_index=True
)
