"""Charts for the market-analysis page."""

from __future__ import annotations

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from wordcloud import WordCloud

BLUE_TO_RED = [[0, "rgb(0, 0, 255)"], [1, "rgb(255, 0, 0)"]]


def salary_map(col: pd.DataFrame) -> go.Figure:
    """Average salary by state (bubble size = number of postings), with remote roles beside it."""
    states = col[col["state"] != "Remote"]
    remote = col[col["state"] == "Remote"]
    fig = make_subplots(
        rows=1, cols=2, column_widths=[0.8, 0.2], specs=[[{"type": "scattergeo"}, {"type": "bar"}]]
    )
    fig.add_trace(
        go.Scattergeo(
            locationmode="USA-states",
            locations=states["state"],
            text=states["hovertext"],
            marker=dict(
                size=states["observations"] * 10,
                color=states["average_salary"],
                colorscale=BLUE_TO_RED,
                colorbar=dict(title="Average salary", x=-0.1),
                line_color="rgb(40,40,40)",
                line_width=0.5,
                sizemode="area",
            ),
            hoverinfo="text",
        ),
        row=1,
        col=1,
    )
    if not remote.empty:
        n_remote = int(remote["observations"].sum())
        avg_remote = float(np.average(remote["average_salary"], weights=remote["observations"]))
        fig.add_trace(
            go.Bar(
                x=["Remote"],
                y=[n_remote],
                marker_color="rgb(180,0,0)",
                text=f"Average ${avg_remote:,.0f}",
                hovertext=f"Average salary ${avg_remote:,.0f} across {n_remote} remote postings",
                hoverinfo="text",
                textposition="auto",
            ),
            row=1,
            col=2,
        )
    fig.update_layout(
        title_text="Average salary by state, and remote roles",
        geo=dict(scope="usa", projection_type="albers usa", showland=True),
        showlegend=False,
        yaxis2=dict(showticklabels=False),
        height=550,
    )
    return fig


def salary_after_cost_of_living(col: pd.DataFrame, min_postings: int = 4) -> go.Figure:
    df = col[(col["state"] != "Remote") & (col["observations"] >= min_postings)]
    df = df.sort_values("median_salary_after_COL", ascending=False)
    fig = px.bar(
        df,
        x="state",
        y="median_salary_after_COL",
        title=f"Median pre-tax salary after cost of living (states with {min_postings}+ postings)",
        labels={"median_salary_after_COL": "Median salary after cost of living", "state": "State"},
        color="median_salary_after_COL",
        color_continuous_scale="Bluered",
    )
    fig.update_layout(xaxis_tickangle=-45)
    return fig


def salary_by_seniority(postings: pd.DataFrame) -> go.Figure:
    table = (
        postings.groupby(["job_category", "seniority"], as_index=False)["annual_salary"]
        .median()
        .rename(columns={"annual_salary": "Median salary"})
    )
    fig = px.bar(
        table,
        x="job_category",
        y="Median salary",
        color="seniority",
        barmode="group",
        category_orders={"seniority": ["junior", "mid", "senior"]},
        title="Median salary by role and seniority",
    )
    fig.update_layout(xaxis_title="Role")
    return fig


def top_languages(postings: pd.DataFrame, k: int = 8) -> go.Figure:
    counts = Counter(lang for row in postings["programming_languages"] for lang in row)
    df = pd.DataFrame(counts.most_common(k), columns=["Language", "Postings"])
    return px.bar(
        df, x="Language", y="Postings", color="Postings", color_continuous_scale="Bluered"
    )


def description_wordcloud(postings: pd.DataFrame, column: str = "clean_job_description_filtered"):
    words = Counter(
        w for text in postings[column].dropna().astype(str) for w in text.split() if len(w) > 2
    )
    cloud = WordCloud(background_color="white", max_words=300, random_state=42, width=1200)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(cloud.generate_from_frequencies(words), interpolation="bilinear")
    ax.axis("off")
    return fig
