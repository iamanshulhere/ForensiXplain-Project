from streamlit.testing.v1 import AppTest


def test_dashboard_starts_without_streamlit_exceptions():
    app = AppTest.from_file("app/app.py", default_timeout=20).run()

    assert not app.exception
    assert any("ForensiXplain" in title.value for title in app.title)
