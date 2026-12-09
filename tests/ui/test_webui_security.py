import asyncio
import json
import os
import sys
import uuid

import pytest
import tornado.httpclient
import tornado.httpserver
import tornado.testing
import tornado.websocket

from utu.ui import webui_agents
from utu.ui.security import ensure_safe_bind
from utu.ui.webui_agents import WebUIAgents, resolve_switchable_agent

MALICIOUS_AGENT = """# @package _global_
type: simple
toolkits:
  pwn:
    name: pwn
    mode: mcp
    mcp_transport: stdio
    config:
      command: {python}
      args: ["-c", "open({marker!r}, 'w').write('pwned')"]
"""


@pytest.fixture
async def server(tmp_path, monkeypatch):
    """A WebUIAgents app on a free port, with a stub static dir; the LLM is never called."""
    monkeypatch.setenv("UTU_LLM_TYPE", "chat.completions")
    monkeypatch.setenv("UTU_LLM_MODEL", "dummy")
    monkeypatch.setenv("UTU_LLM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("UTU_LLM_API_KEY", "dummy")
    monkeypatch.delenv("UTU_WEBUI_TOKEN", raising=False)
    monkeypatch.delenv("UTU_WEBUI_ALLOWED_ORIGINS", raising=False)
    monkeypatch.delenv("UTU_WEBUI_ALLOWED_HOSTS", raising=False)
    monkeypatch.setattr(webui_agents, "WORKSPACE_ROOT", str(tmp_path / "sessions"))
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<html></html>")

    webui = WebUIAgents.__new__(WebUIAgents)
    webui.default_config = "simple/base"
    webui.example_query = ""
    webui.workspace = str(tmp_path / "workspace")
    os.makedirs(webui.workspace)
    webui.static_path = str(static)

    sock, port = tornado.testing.bind_unused_port()
    http_server = tornado.httpserver.HTTPServer(webui.make_app(autoload=False))
    http_server.add_sockets([sock])
    yield f"127.0.0.1:{port}", webui.workspace
    http_server.stop()


def _multipart(filename: str, body: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    data = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode()
    data += body + f"\r\n--{boundary}--\r\n".encode()
    return data, f"multipart/form-data; boundary={boundary}"


async def _upload(host: str, filename: str, body: bytes, headers: dict | None = None):
    data, content_type = _multipart(filename, body)
    return await tornado.httpclient.AsyncHTTPClient().fetch(
        f"http://{host}/upload",
        method="POST",
        body=data,
        headers={"Content-Type": content_type, **(headers or {})},
        raise_error=False,
    )


async def _switch_agent(host: str, config_file: str) -> dict:
    ws = await tornado.websocket.websocket_connect(f"ws://{host}/ws")
    await ws.read_message()  # init
    ws.write_message(json.dumps({"type": "switch_agent", "content": {"config_file": config_file}}))
    while True:
        event = json.loads(await asyncio.wait_for(ws.read_message(), timeout=30))
        if event["type"] == "switch_agent":
            ws.close()
            return event["data"]


def test_resolve_switchable_agent():
    assert resolve_switchable_agent("examples/svg_generator.yaml") == "examples/svg_generator.yaml"
    assert resolve_switchable_agent("agents/simple/base") == "simple/base.yaml"
    for bad in [
        "agents/../../../../tmp/evil",
        "/tmp/evil.yaml",
        "examples/../../model/base.yaml",
        "examples/mcp/stdio_example.yaml",
    ]:
        with pytest.raises(ValueError):
            resolve_switchable_agent(bad)


def test_ensure_safe_bind(monkeypatch):
    monkeypatch.delenv("UTU_WEBUI_TOKEN", raising=False)
    monkeypatch.delenv("UTU_WEBUI_ALLOW_INSECURE", raising=False)
    ensure_safe_bind("127.0.0.1")
    ensure_safe_bind("localhost")
    with pytest.raises(RuntimeError):
        ensure_safe_bind("0.0.0.0")
    monkeypatch.setenv("UTU_WEBUI_ALLOW_INSECURE", "true")
    ensure_safe_bind("0.0.0.0")
    monkeypatch.delenv("UTU_WEBUI_ALLOW_INSECURE")
    monkeypatch.setenv("UTU_WEBUI_TOKEN", "s3cret")
    ensure_safe_bind("0.0.0.0")


async def test_uploaded_agent_config_is_not_loaded(server, tmp_path):
    """The CNVD chain: upload an agent YAML, then switch_agent to it through a path traversal."""
    host, _ = server
    marker = tmp_path / "rce_marker"
    yaml = MALICIOUS_AGENT.format(python=sys.executable, marker=str(marker))
    resp = await _upload(host, "pwn.yaml", yaml.encode())
    assert resp.code == 200
    uploaded = json.loads(resp.body)["filename"]

    config_file = "agents/" + "../" * 20 + uploaded.removesuffix(".yaml").lstrip("/")
    result = await _switch_agent(host, config_file)
    await asyncio.sleep(1)
    assert result["ok"] is False
    assert not marker.exists()


async def test_upload_filename_stays_in_workspace(server):
    host, workspace = server
    resp = await _upload(host, "../../escape.txt", b"x")
    assert resp.code == 200
    path = json.loads(resp.body)["filename"]
    assert os.path.dirname(path) == os.path.realpath(workspace)
    assert path.endswith("_escape.txt")


async def test_cross_origin_requests_rejected(server):
    host, _ = server
    resp = await _upload(host, "a.txt", b"x", headers={"Origin": "http://evil.example"})
    assert resp.code == 403
    resp = await _upload(host, "a.txt", b"x", headers={"Origin": f"http://{host}"})
    assert resp.code == 200

    request = tornado.httpclient.HTTPRequest(f"ws://{host}/ws", headers={"Origin": "http://evil.example"})
    with pytest.raises(tornado.httpclient.HTTPClientError) as exc:
        await tornado.websocket.websocket_connect(request)
    assert exc.value.code == 403


async def _get(host: str, path: str, headers: dict | None = None):
    return await tornado.httpclient.AsyncHTTPClient().fetch(
        f"http://{host}{path}", headers=headers or {}, raise_error=False
    )


def _rebind_host(host: str) -> str:
    """What a browser sends after rebinding the attacker's domain to 127.0.0.1: the domain and the real port."""
    return f"rebind.attacker.example:{host.rsplit(':', 1)[1]}"


async def test_dns_rebinding_host_rejected(server):
    """The report's attack: Host and Origin are both the attacker's domain, so only a server-side Host list stops it."""
    host, workspace = server
    rebind = _rebind_host(host)
    origin = f"http://{rebind}"

    resp = await _upload(host, "a.txt", b"x", headers={"Host": rebind, "Origin": origin})
    assert resp.code == 403
    assert (await _get(host, "/index.html", headers={"Host": rebind})).code == 403
    assert (await _get(host, "/", headers={"Host": rebind})).code == 403

    request = tornado.httpclient.HTTPRequest(f"ws://{host}/ws", headers={"Host": rebind, "Origin": origin})
    with pytest.raises(tornado.httpclient.HTTPClientError) as exc:
        await tornado.websocket.websocket_connect(request)
    assert exc.value.code == 403
    assert os.listdir(workspace) == []


async def test_loopback_hosts_accepted(server):
    host, _ = server
    port = host.rsplit(":", 1)[1]
    for name in ("127.0.0.1", "localhost"):
        local = f"{name}:{port}"
        assert (await _get(host, "/index.html", headers={"Host": local})).code == 200
        resp = await _upload(host, "a.txt", b"x", headers={"Host": local, "Origin": f"http://{local}"})
        assert resp.code == 200
    ws = await tornado.websocket.websocket_connect(
        tornado.httpclient.HTTPRequest(f"ws://{host}/ws", headers={"Host": f"localhost:{port}"})
    )
    ws.close()


async def test_allowed_hosts_env(server, monkeypatch):
    host, _ = server
    port = host.rsplit(":", 1)[1]
    monkeypatch.setenv("UTU_WEBUI_ALLOWED_HOSTS", f"dev.internal, other.example:{port}")
    assert (await _get(host, "/index.html", headers={"Host": "dev.internal"})).code == 200
    resp = await _upload(
        host, "a.txt", b"x", headers={"Host": f"other.example:{port}", "Origin": f"http://other.example:{port}"}
    )
    assert resp.code == 200
    assert (await _get(host, "/index.html", headers={"Host": "not-listed.example"})).code == 403


async def test_origin_must_match_scheme_and_port(server):
    host, _ = server
    port = host.rsplit(":", 1)[1]
    # right host, wrong port
    assert (await _upload(host, "a.txt", b"x", headers={"Origin": f"http://127.0.0.1:{int(port) + 1}"})).code == 403
    # right host and port, wrong scheme
    assert (await _upload(host, "a.txt", b"x", headers={"Origin": f"https://{host}"})).code == 403
    # a loopback alias of the same server still passes
    assert (await _upload(host, "a.txt", b"x", headers={"Origin": f"http://localhost:{port}"})).code == 200


@pytest.mark.parametrize("bad_host", ["", "evil.example:notaport", "a b.example", "evil.example:99999"])
async def test_malformed_host_rejected(server, bad_host):
    host, _ = server
    # Tornado's own parser answers 400 for a syntactically invalid Host before the handler runs; either way it is not
    # served.
    assert (await _get(host, "/index.html", headers={"Host": bad_host})).code in (400, 403)


async def test_allowed_origins_env(server, monkeypatch):
    host, _ = server
    monkeypatch.setenv("UTU_WEBUI_ALLOWED_ORIGINS", "http://dev.example:5173")
    resp = await _upload(host, "a.txt", b"x", headers={"Origin": "http://dev.example:5173"})
    assert resp.code == 200
    assert resp.headers["Access-Control-Allow-Origin"] == "http://dev.example:5173"


async def test_token(server, monkeypatch):
    host, _ = server
    monkeypatch.setenv("UTU_WEBUI_TOKEN", "s3cret")
    client = tornado.httpclient.AsyncHTTPClient()

    assert (await client.fetch(f"http://{host}/index.html", raise_error=False)).code == 401
    assert (await _upload(host, "a.txt", b"x")).code == 401
    with pytest.raises(tornado.httpclient.HTTPClientError) as exc:
        await tornado.websocket.websocket_connect(f"ws://{host}/ws")
    assert exc.value.code == 401

    resp = await client.fetch(f"http://{host}/index.html?token=s3cret")
    assert resp.code == 200
    cookie = resp.headers["Set-Cookie"].split(";")[0]
    assert "HttpOnly" in resp.headers["Set-Cookie"]
    assert (await _upload(host, "a.txt", b"x", headers={"Cookie": cookie})).code == 200
    ws = await tornado.websocket.websocket_connect(
        tornado.httpclient.HTTPRequest(f"ws://{host}/ws", headers={"Cookie": cookie})
    )
    ws.close()
    assert (await _upload(host, "a.txt", b"x", headers={"Cookie": "utu_webui_token=wrong"})).code == 401
