from streamlit.testing.v1 import AppTest


def test_workbench_renders_with_demo_data():
    app = AppTest.from_file("app.py").run(timeout=60)
    assert not app.exception
