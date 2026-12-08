import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_starts_when_script_directory_shadows_app_package(monkeypatch):
    repository_root = Path(__file__).resolve().parents[1]
    app_directory = repository_root / "app"
    cached_app_modules = {
        name: sys.modules[name]
        for name in ("app", "app.data_loader")
        if name in sys.modules
    }
    for name in ("app", "app.data_loader"):
        sys.modules.pop(name, None)

    monkeypatch.syspath_prepend(str(app_directory))
    try:
        app = AppTest.from_file(
            str(app_directory / "app.py"), default_timeout=20
        ).run()

        assert not app.exception
        assert any("ForensiXplain" in title.value for title in app.title)
    finally:
        for name in ("app", "app.data_loader"):
            sys.modules.pop(name, None)
        sys.modules.update(cached_app_modules)
