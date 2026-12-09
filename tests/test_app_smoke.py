from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_workbench_renders_with_demo_data():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=60)
    assert not app.exception
