"""Access control shared by the WebUI servers.

- Host: every request must arrive under a name this server actually answers to: a loopback name
  (``127.0.0.1``, ``localhost``, ``[::1]``) with the server's own port, or a name listed in
  ``UTU_WEBUI_ALLOWED_HOSTS``. A page that resolves its own domain to 127.0.0.1 (DNS rebinding) sends that
  domain in ``Host``, so this check is what stops it; nothing may rely on the ``Host`` header being honest.
- Origin: WebSocket and upload requests must come from the page's own origin, or from an origin listed in
  ``UTU_WEBUI_ALLOWED_ORIGINS`` (comma separated, ``*`` allows any). Scheme, host and effective port are compared,
  never the hostname alone. Requests without an ``Origin`` header (non-browser clients) pass, but still get the
  Host check.
- Token: when ``UTU_WEBUI_TOKEN`` is set, every request must carry it. Open ``/?token=<token>`` once; the server then
  stores it in an HttpOnly, SameSite=Strict cookie. The ``X-UTU-WebUI-Token`` header is accepted as well.
"""

import hmac
import ipaddress
import logging
from urllib.parse import urlparse

import tornado.web

from utu.utils import EnvUtils

TOKEN_COOKIE = "utu_webui_token"
TOKEN_HEADER = "X-UTU-WebUI-Token"

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
DEFAULT_PORTS = {"http": 80, "https": 443}


def get_token() -> str:
    return EnvUtils.get_env("UTU_WEBUI_TOKEN", "")


def get_allowed_origins() -> list[str]:
    raw = EnvUtils.get_env("UTU_WEBUI_ALLOWED_ORIGINS", "")
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]


def get_allowed_hosts() -> list[str]:
    raw = EnvUtils.get_env("UTU_WEBUI_ALLOWED_HOSTS", "")
    return [h.strip().lower() for h in raw.split(",") if h.strip()]


def split_host(value: str | None) -> tuple[str, int | None]:
    """Split a ``Host`` header or a URL netloc into a lowercased hostname and a port.

    IPv6 literals lose their brackets; a trailing dot is dropped. Raises ``ValueError`` for malformed input, which
    callers turn into a rejection: a ``Host`` we cannot parse is not a name this server answers to.
    """
    if not value or not value.strip():
        raise ValueError("missing host")
    value = value.strip()
    port: str | None = None
    if value.startswith("["):
        end = value.find("]")
        if end < 0:
            raise ValueError(f"malformed host: {value!r}")
        host, rest = value[1:end].lower(), value[end + 1 :]
        if rest:
            if not rest.startswith(":"):
                raise ValueError(f"malformed host: {value!r}")
            port = rest[1:]
    elif value.count(":") == 1:
        host, port = value.rsplit(":", 1)
        host = host.lower()
    else:
        # no port, or a bare IPv6 literal (RFC 7230 requires brackets, but parse both)
        host = value.lower()
    host = host.rstrip(".")
    if not host or any(c in host for c in " /\\"):
        raise ValueError(f"malformed host: {value!r}")
    if port in (None, ""):
        return host, None
    if not port.isdigit() or not 0 < int(port) < 65536:
        raise ValueError(f"malformed port in host: {value!r}")
    return host, int(port)


def server_port(handler: tornado.web.RequestHandler) -> int | None:
    """The port this server is listening on, taken from the connection, never from the ``Host`` header."""
    try:
        return handler.request.connection.stream.socket.getsockname()[1]
    except Exception:  # pylint: disable=broad-except
        return None


def is_loopback_bind(bind_ip: str | None) -> bool:
    """Whether the server binds to a loopback address. Unknown means the local default, which is a loopback."""
    if not bind_ip:
        return True
    try:
        return ipaddress.ip_address(bind_ip).is_loopback
    except ValueError:
        return bind_ip == "localhost"


def _matches_allowed_host(entry: str, host: str, effective_port: int) -> bool:
    """Match one ``UTU_WEBUI_ALLOWED_HOSTS`` entry; an entry with a port must match it, one without any port."""
    entry_host, entry_port = (entry.split(":", 1) + [None])[:2] if entry.count(":") == 1 else (entry, None)
    entry_host = entry_host.strip().lower().rstrip(".")
    if entry_host != host:
        return False
    if entry_port in (None, ""):
        return True
    return entry_port.strip().isdigit() and int(entry_port) == effective_port


def _is_loopback_name(handler: tornado.web.RequestHandler, host: str, port: int | None) -> bool:
    if host not in LOOPBACK_HOSTS:
        return False
    effective_port = port if port is not None else DEFAULT_PORTS.get(handler.request.protocol, 80)
    return effective_port == server_port(handler)


def is_host_allowed(handler: tornado.web.RequestHandler, bind_ip: str | None = None) -> bool:
    """Whether the request's ``Host`` is a name this server answers to."""
    try:
        host, port = split_host(handler.request.host)
    except ValueError:
        return False
    if _is_loopback_name(handler, host, port):
        return True
    effective_port = port if port is not None else DEFAULT_PORTS.get(handler.request.protocol, 80)
    if any(_matches_allowed_host(entry, host, effective_port) for entry in get_allowed_hosts()):
        return True
    # A non-loopback bind without UTU_WEBUI_ALLOWED_HOSTS cannot know its public name (reverse proxy, container),
    # so it keeps accepting any syntactically valid Host. ensure_safe_bind makes such a deployment carry a token.
    return not is_loopback_bind(bind_ip)


def require_trusted_host(handler: tornado.web.RequestHandler, bind_ip: str | None = None) -> None:
    if not is_host_allowed(handler, bind_ip):
        raise tornado.web.HTTPError(403, reason=f"Host not allowed: {handler.request.host}")


def origin_parts(origin: str) -> tuple[str, str, int]:
    """Split an ``Origin`` into (scheme, host, effective port), raising ``ValueError`` when it is not an http one."""
    parsed = urlparse(origin.strip())
    scheme = parsed.scheme.lower()
    if scheme not in DEFAULT_PORTS:
        raise ValueError(f"not an http origin: {origin!r}")
    host, port = split_host(parsed.netloc)
    return scheme, host, port if port is not None else DEFAULT_PORTS[scheme]


def is_origin_allowed(handler: tornado.web.RequestHandler, origin: str | None, bind_ip: str | None = None) -> bool:
    """Same-origin requests and requests without an Origin header (non-browser clients) pass.

    The origin is compared with the request's own ``Host``, which ``is_host_allowed`` has already accepted, so a
    rebinding page cannot steer the comparison by sending its own domain in both headers.
    """
    if not origin:
        return True
    allowed = get_allowed_origins()
    if "*" in allowed or origin.rstrip("/").lower() in {o.lower() for o in allowed}:
        return True
    if not is_host_allowed(handler, bind_ip):
        return False
    try:
        scheme, host, port = origin_parts(origin)
        req_host, req_port = split_host(handler.request.host)
    except ValueError:
        return False
    req_effective_port = req_port if req_port is not None else DEFAULT_PORTS[scheme]
    if host == req_host and port == req_effective_port:
        # A loopback name must also match the connection's scheme; for a name listed in UTU_WEBUI_ALLOWED_HOSTS
        # the browser may say https while the connection here is http (TLS terminated in front of us).
        return scheme == handler.request.protocol or req_host not in LOOPBACK_HOSTS
    # localhost and 127.0.0.1 are the same server: a page opened on one may talk to the other.
    return (
        scheme == handler.request.protocol
        and host in LOOPBACK_HOSTS
        and req_host in LOOPBACK_HOSTS
        and port == server_port(handler)
    )


def _supplied_token(handler: tornado.web.RequestHandler) -> str:
    return (
        handler.get_query_argument("token", None)
        or handler.request.headers.get(TOKEN_HEADER)
        or handler.get_cookie(TOKEN_COOKIE)
        or ""
    )


def is_token_valid(handler: tornado.web.RequestHandler) -> bool:
    token = get_token()
    if not token:
        return True
    return hmac.compare_digest(_supplied_token(handler).encode(), token.encode())


def require_token(handler: tornado.web.RequestHandler) -> None:
    if not is_token_valid(handler):
        raise tornado.web.HTTPError(401, reason="Unauthorized")


class ProtectedStaticFileHandler(tornado.web.StaticFileHandler):
    """Serves the frontend; with a token configured, also turns ``?token=`` into the session cookie."""

    def prepare(self):
        require_trusted_host(self, self.settings.get("bind_ip"))
        require_token(self)
        token = get_token()
        if token and self.get_query_argument("token", None):
            self.set_cookie(TOKEN_COOKIE, token, httponly=True, samesite="Strict")


class RootRedirectHandler(tornado.web.RedirectHandler):
    """``/`` -> ``/index.html``, behind the same Host check as every other route."""

    def prepare(self):
        require_trusted_host(self, self.settings.get("bind_ip"))


def ensure_safe_bind(ip: str) -> None:
    """Refuse to listen on a non-loopback address without a token, unless UTU_WEBUI_ALLOW_INSECURE=true."""
    try:
        loopback = ipaddress.ip_address(ip).is_loopback
    except ValueError:
        loopback = ip == "localhost"
    if loopback or get_token():
        return
    message = (
        f"WebUI listens on {ip} without UTU_WEBUI_TOKEN: anyone who can reach it can run agents, including "
        "agents with shell tools."
    )
    if EnvUtils.get_env("UTU_WEBUI_ALLOW_INSECURE", "false").lower() == "true":
        logging.warning(message + " Allowed by UTU_WEBUI_ALLOW_INSECURE=true.")
        return
    raise RuntimeError(
        message + " Set UTU_WEBUI_TOKEN, or set UTU_WEBUI_ALLOW_INSECURE=true if an authenticating reverse proxy "
        "already protects it."
    )
