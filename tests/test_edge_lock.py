"""Edge lock (``EdgeLockMiddleware``): offline tests with a stub inner app."""

import hashlib

from starlette.testclient import TestClient

from wsa import public_app as pa

LOCKED = "origin.example.org"  # stands for the cluster host
SECRET, OTHER = "s3cret", "rotated"
SALT = b"x" * 32


def sha(x):
    return hashlib.sha256(x.encode()).hexdigest()


async def inner(scope, receive, send):
    """Answers 200 with the edge IP the middleware set and the client id derived from the scope."""
    if scope["type"] != "http":
        return
    ident = pa.ClientIdentity(["10.0.0.0/8"], salt_factory=lambda: SALT)
    body = f"{scope.get(pa.EDGE_SCOPE_KEY)}|{ident.from_scope(scope)}".encode()
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": body})


def client(hashes, hosts=(LOCKED,), peer="198.51.100.7"):
    app = pa.EdgeLockMiddleware(inner, hashes, hosts)
    return TestClient(app, base_url=f"https://{LOCKED}", client=(peer, 1234), follow_redirects=False)


def expected_id(ip):
    return pa.ClientIdentity(salt_factory=lambda: SALT).client_id(ip, {})


def test_lock_off_passes_everything():
    c = client([])
    r = c.get("/about", headers={"x-ourrs-client-ip": "203.0.113.5"})
    assert r.status_code == 200 and r.text == f"None|{expected_id('198.51.100.7')}"


def test_unlocked_host_passes_and_spoofed_ip_ignored():
    c = client([sha(SECRET)])
    r = c.get("/readyz", headers={"host": "10.1.2.3:8000", "x-ourrs-client-ip": "203.0.113.5"})
    assert r.status_code == 200
    assert r.text == f"None|{expected_id('198.51.100.7')}"


def test_valid_edge_passes_and_uses_client_ip():
    c = client([sha(SECRET)])
    r = c.get("/x", headers={"x-ours-edge": SECRET, "x-ourrs-client-ip": "203.0.113.5",
                             "x-forwarded-for": "9.9.9.9"})
    assert r.status_code == 200
    assert r.text == f"203.0.113.5|{expected_id('203.0.113.5')}"


def test_valid_edge_with_garbage_ip_falls_back_to_peer():
    c = client([sha(SECRET)])
    r = c.get("/x", headers={"x-ours-edge": SECRET, "x-ourrs-client-ip": "not-an-ip"})
    assert r.status_code == 200
    assert r.text == f"None|{expected_id('198.51.100.7')}"


def test_missing_or_wrong_edge_redirects_with_path_and_query():
    c = client([sha(SECRET)])
    for headers in ({}, {"x-ours-edge": "guess"}, {"x-ourrs-client-ip": "203.0.113.5"}):
        r = c.get("/api?q=open+web&view=agent", headers=headers)
        assert r.status_code == 308
        assert r.headers["location"] == "https://websearchactions.ourrs.eu/api?q=open+web&view=agent"
    assert c.get("/").headers["location"] == "https://websearchactions.ourrs.eu/"


def test_host_with_port_and_case_is_locked():
    c = client([sha(SECRET)])
    assert c.get("/", headers={"host": LOCKED.upper() + ":443"}).status_code == 308


def test_two_hashes_for_rotation():
    c = client([sha(SECRET), sha(OTHER)])
    for secret in (SECRET, OTHER):
        assert c.get("/", headers={"x-ours-edge": secret}).status_code == 200
    assert c.get("/", headers={"x-ours-edge": "third"}).status_code == 308


def test_split_csv():
    assert pa.split_csv(" A, b ,,") == ["a", "b"] and pa.split_csv("") == []
