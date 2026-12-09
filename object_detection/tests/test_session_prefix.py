from service.materialize import build_session_prefix, validate_prefix


def test_build_session_prefix_template_typo():
    sid = "63da9060d3e248f9b06433a128fbf55f"
    tpl = "sessions/cliente-demo/{id}}"
    prefix = build_session_prefix(sid, tpl)
    assert prefix == f"sessions/cliente-demo/{sid}"
    validate_prefix(prefix)


def test_build_session_prefix_full_path():
    assert build_session_prefix("sessions/foo/bar", "ignored") == "sessions/foo/bar"