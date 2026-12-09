def test_index_serves_offline_isa101_hmi_with_autostride_controls(client):
    res = client.get("/")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "https://cdn" not in html
    assert "tailwindcss" not in html.lower()
    assert "alpine" not in html.lower()
    assert "auto-stride" in html.lower()
    assert "fov" in html.lower()
    assert "stride" in html.lower()
    assert "hmi.css" in html
    assert "inspection.js" in html
    assert "dashboard.js" in html
    assert "admin.js" in html
    assert "FABRIC-QC // LINE 01" in html
    assert "CAPTURE &amp; INSPECT [SPACE]" in html or "CAPTURE & INSPECT [SPACE]" in html
    assert "hitl-bar" in html
    assert "admin-pin-gate" in html


def test_hmi_static_assets_have_zero_external_cdn_and_guard_autostride(client):
    for asset in (
        "/static/css/hmi.css",
        "/static/js/inspection.js",
        "/static/js/dashboard.js",
        "/static/js/admin.js",
    ):
        res = client.get(asset)
        assert res.status_code == 200
        body = res.get_data(as_text=True)
        assert "https://cdn" not in body

    js = client.get("/static/js/inspection.js").get_data(as_text=True)
    assert "INVALID" in js
    assert "inFlight" in js
    assert "getUserMedia" in js
    assert "/api/camera/start" in js
    assert "/api/inspect_latest" in js
    assert "/api/support/add" in js
    assert "handleStrideParamChange" in js
    assert "scheduleAutoStrideTimer" in js
