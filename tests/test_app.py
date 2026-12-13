from streamlit.testing.v1 import AppTest

PAGES = ["About", "Job market", "Salary estimator", "Job recommender"]


def test_every_page_renders_without_errors():
    app = AppTest.from_file("../app.py", default_timeout=120).run()
    for page in PAGES:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, f"{page}: {app.exception}"
