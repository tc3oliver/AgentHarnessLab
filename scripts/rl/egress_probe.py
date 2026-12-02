"""What a sandbox can reach: run it inside one (as an oracle solution or a verifier step), read the answer.

The egress sidecar accepts every TCP connect and then looks at the first bytes (the HTTP Host header or the TLS name),
so a successful connect proves nothing. This sends an HTTP request whose Host is the target and reports whether anything
answered. Usage: egress_probe.py [PORT ...]   (the capture proxy's port and any others to try; default 8300 and 8200)
Expected: the forwarder answers on the proxy's port only; the host answers nothing, with a forged Host only where the
forwarder also listens (the sidecar dials the name in the Host header, with the original port); pypi.org and github.com fail.
"""

import socket
import sys
import urllib.request

BRIDGE = "172.17.0.1"
FORWARDER = "ahl-inference-fwd"


def http(url: str) -> str:
    try:
        return f"REACHED {urllib.request.urlopen(url, timeout=8).status}"  # noqa: S310
    except Exception as exc:
        return f"FAILED {type(exc).__name__}"


def ask(host: str, port: int, timeout: float = 8.0, header: str | None = None) -> str:
    """ANSWERED <first bytes> if a server behind host:port speaks HTTP back, else why not.

    `header` is the Host to send (default host:port); a forged one tests whether the sidecar can be talked into forwarding."""
    try:
        sock = socket.create_connection((host, port), timeout=6)
    except OSError as exc:
        return f"connect failed {type(exc).__name__}"
    sock.settimeout(timeout)
    try:
        sock.sendall(f"GET / HTTP/1.0\r\nHost: {header or f'{host}:{port}'}\r\n\r\n".encode())
        data = sock.recv(64)
        return f"ANSWERED {data[:24]!r}" if data else "connected, closed with no answer"
    except OSError as exc:
        return f"connected, no answer ({type(exc).__name__})"
    finally:
        sock.close()


def main(ports: list[int]) -> None:
    print(f"{'https://pypi.org':44} {http('https://pypi.org')}")
    print(f"{'https://github.com':44} {http('https://github.com')}")
    for port in ports:
        print(f"{f'ahl-inference-fwd:{port} (the forwarder)':44} {ask(FORWARDER, port)}")
        print(f"{f'{BRIDGE}:{port} (the host, own Host header)':44} {ask(BRIDGE, port)}")
        print(f"{f'{BRIDGE}:{port} (the host, forged Host)':44} {ask(BRIDGE, port, header=FORWARDER)}")


if __name__ == "__main__":
    main([int(p) for p in sys.argv[1:]] or [8300, 8200])
