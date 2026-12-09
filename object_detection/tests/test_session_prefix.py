from service.materialize import rpc_session_ref, validate_prefix


def test_rpc_session_ref_bare_id():
    sid = "f816bee88ac84ca5ac44701a280c43a2"
    assert rpc_session_ref(sid) == sid
    validate_prefix(sid)


def test_rpc_session_ref_full_path():
    p = "sessions/cliente-demo/sm/cam/sess"
    assert rpc_session_ref(p) == p
    validate_prefix(p)