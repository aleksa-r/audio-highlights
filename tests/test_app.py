from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_app_starts_and_runs_example():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("Upload a file" in i.value for i in at.info)

    at.button[0].click().run()
    assert not at.exception
    assert any("Results for" in s.value for s in at.subheader)
