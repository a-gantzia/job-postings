"""TechSight: a Streamlit app for US data and ML job postings (2022-2023).

streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import requests
import streamlit as st

from techsight import plots
from techsight.data import (
    COMPANY_REVENUES,
    COMPANY_SIZES,
    SENIORITY_LEVELS,
    load_postings,
    salary_by_state,
)
from techsight.description_salary import predict_band
from techsight.recommender import JobRecommender
from techsight.salary_model import LANGUAGES, MODEL_PATH, SalaryModel

ROLES = {
    "Data Scientist": "data scientist",
    "Data Analyst": "data analyst",
    "Data Engineer": "data engineer",
    "Machine Learning Engineer": "machine learning engineer",
}


@st.cache_data
def postings() -> pd.DataFrame:
    return load_postings()


@st.cache_resource
def salary_model() -> SalaryModel:
    if MODEL_PATH.exists():
        return SalaryModel.load()
    return SalaryModel.train(postings())


@st.cache_resource
def recommender() -> JobRecommender:
    return JobRecommender(postings())


def choices(column: str) -> list[str]:
    return sorted(postings()[column].dropna().unique())


def about() -> None:
    st.title("TechSight")
    st.write(
        f"Salary insight and job matching built on {len(postings()):,} US data and machine "
        "learning job postings scraped from Glassdoor in 2022 and 2023."
    )
    st.markdown(
        "- **Job market:** salary by state, after living costs, by seniority, and the skills "
        "postings ask for.\n"
        "- **Salary estimator:** a gradient-boosted model with an 80% range.\n"
        "- **Job recommender:** postings that best match your skills and preferred locations."
    )


def job_market() -> None:
    st.title("The job market")
    role = ROLES[st.selectbox("Role", list(ROLES))]
    df = postings()[postings()["job_category"] == role]
    st.write(f"Based on {len(df)} postings for this role.")
    by_state = salary_by_state(df)
    st.plotly_chart(plots.salary_map(by_state), use_container_width=True)
    st.plotly_chart(plots.salary_after_cost_of_living(by_state), use_container_width=True)
    st.plotly_chart(plots.salary_by_seniority(postings()), use_container_width=True)
    st.subheader("Skills in demand")
    st.plotly_chart(plots.top_languages(df), use_container_width=True)
    st.pyplot(plots.description_wordcloud(df))


def salary_estimator() -> None:
    st.title("Salary estimator")
    model = salary_model()
    answers = {
        "job_category": ROLES[st.selectbox("Role", list(ROLES))],
        "seniority": st.selectbox("Seniority", SENIORITY_LEVELS, index=1),
        "state": st.selectbox("Location", choices("state")),
        "programming_languages": st.multiselect("Programming languages", LANGUAGES),
        "skills": st.multiselect("Skills", sorted(model.features.skills)),
        "company_type": st.selectbox("Company type", choices("company_type")),
        "company_sector": st.selectbox("Company sector", choices("company_sector")),
        "company_size": st.selectbox("Company size", COMPANY_SIZES),
        "company_revenue": st.selectbox("Company revenue", COMPANY_REVENUES),
    }
    result = model.estimate(answers)
    st.metric("Estimated salary", f"${result['estimate']:,.0f}")
    st.caption(
        f"80% of similar postings fall between ${result['low']:,.0f} and ${result['high']:,.0f}. "
        f"Cross-validated mean absolute error: ${model.cv_scores[model.name]['mae']:,.0f}."
    )

    with st.expander("Estimate from a job description (Hugging Face model)"):
        description = st.text_area("Job description")
        token = st.text_input("Hugging Face API token", type="password")
        if st.button("Estimate band") and description and token:
            try:
                st.success(f"Salary band: {predict_band(description, token)}")
            except requests.RequestException as err:
                st.error(f"The Hugging Face API call failed: {err}")


def job_recommender() -> None:
    st.title("Job recommender")
    skills = st.text_input("Your skills and languages (comma-separated)", "python, sql")
    areas = st.text_input("Where you would like to work (comma-separated)", "remote")
    split = lambda text: [part.strip() for part in text.split(",") if part.strip()]  # noqa: E731
    matches = recommender().recommend(split(skills), split(areas))
    if matches.empty:
        st.info("Enter at least one skill or location.")
    else:
        st.dataframe(matches, hide_index=True)


PAGES = {
    "About": about,
    "Job market": job_market,
    "Salary estimator": salary_estimator,
    "Job recommender": job_recommender,
}

page = st.sidebar.radio("TechSight", list(PAGES))
PAGES[page]()
