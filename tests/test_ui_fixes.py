import re
from pathlib import Path

from app.models import FabricProfile, db


BASE_DIR = Path(__file__).resolve().parent.parent


def test_dashboard_shows_actual_profile_count(app, client):
    with app.app_context():
        profile = FabricProfile(name="denim-profile")
        db.session.add(profile)
        db.session.commit()

    response = client.get("/profiles/dashboard")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    match = re.search(
        r"Profiles Available</h3>\s*<p[^>]*>(\d+)</p>",
        html,
        re.DOTALL,
    )
    assert match is not None
    assert match.group(1) == "1"


def test_inspection_capture_main_does_not_autosubmit():
    js = (BASE_DIR / "app" / "static" / "js" / "inspection.js").read_text(encoding="utf-8")
    assert "inFlight: false" in js
    assert "autoStrideActive: false" in js


def test_inspection_form_columns_fit_12_grid():
    html = (BASE_DIR / "app" / "templates" / "inspection.html").read_text(encoding="utf-8")
    form_match = re.search(
        r'<form id="inspection-form".*?</form>',
        html,
        re.DOTALL,
    )
    assert form_match is not None
    form_html = form_match.group(0).split("md:col-span-12")[0]
    top_row_spans = [int(n) for n in re.findall(r"md:col-span-(\d+)", form_html)]
    assert sum(top_row_spans) <= 12


def test_custom_css_has_disabled_button_styles():
    css = (BASE_DIR / "app" / "static" / "css" / "custom.css").read_text(encoding="utf-8")
    assert ".primary-btn:disabled" in css
    assert ".secondary-btn:disabled" in css


def test_adapt_template_wraps_dt_dd_in_dl():
    html = (BASE_DIR / "app" / "templates" / "adapt.html").read_text(encoding="utf-8")
    assert "<dl" in html and "</dl>" in html
