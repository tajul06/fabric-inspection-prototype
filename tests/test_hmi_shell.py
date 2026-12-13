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
    assert 'data-preset="strict"' in html
    assert 'data-preset="balanced"' in html
    assert 'data-preset="lenient"' in html
    assert 'value="preset:balanced" selected' in html
    assert 'value="preset:strict"' in html
    assert 'value="preset:lenient"' in html
    assert 'Default (0.995 / 0.996)' not in html
    assert 'value="0.50"' in html
    assert 'value="0.55"' in html


def test_admin_delete_profile_api(client):
    create_res = client.post(
        "/api/profiles",
        json={
            "name": "Temp Profile",
            "image_threshold": 0.48,
            "pixel_threshold": 0.52,
            "min_component_area": 0.001,
        },
    )
    assert create_res.status_code == 201
    profile_id = create_res.get_json()["profile"]["id"]

    del_res = client.delete(f"/api/profiles/{profile_id}")
    assert del_res.status_code == 200
    assert del_res.get_json()["deleted"] == profile_id

    list_res = client.get("/api/profiles")
    assert all(p["id"] != profile_id for p in list_res.get_json()["profiles"])

    missing_res = client.delete(f"/api/profiles/{profile_id}")
    assert missing_res.status_code == 404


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
