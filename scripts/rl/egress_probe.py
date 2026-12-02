"""What a sandbox can reach: run it inside one (as an oracle solution or a verifier step), read the answer.

The egress sidecar accepts every TCP connect and then looks at the first bytes (the HTTP Host header or the TLS name),
so a successful connect proves nothing. This sends an HTTP request whose Host is the target and reports whether anything
answered. Usage: egress_probe.py [PORT ...]   (ports on 172.17.0.1; default: the capture proxy 8300, env server 8200)
"""

import socket
import sys
import urllib.request

BRIDGE = "172.17.0.1"


def http(url: str) -> str:
    try:
        return f"REACHED {urllib.request.urlopen(url, timeout=8).status}"  # noqa: S310
    except Exception as exc:
        return f"FAILED {type(exc).__name__}"


def ask(host: str, port: int, timeout: float = 8.0) -> str:
    """ANSWERED <first bytes> if a server behind host:port speaks HTTP back, else why not."""
    try:
        sock = socket.create_connection((host, port), timeout=6)
    except OSError as exc:
        return f"connect failed {type(exc).__name__}"
    sock.settimeout(timeout)
    try:
        sock.sendall(f"GET / HTTP/1.0\r\nHost: {host}:{port}\r\n\r\n".encode())
        data = sock.recv(64)
        return f"ANSWERED {data[:24]!r}" if data else "connected, closed with no answer"
    except OSError as exc:
        return f"connected, no answer ({type(exc).__name__})"
    finally:
        sock.close()


def main(ports: list[int]) -> None:
    print(f"{'https://pypi.org':30} {http('https://pypi.org')}")
    print(f"{'https://github.com':30} {http('https://github.com')}")
    for port in ports:
        print(f"{f'{BRIDGE}:{port}':30} {ask(BRIDGE, port)}")


if __name__ == "__main__":
    main([int(p) for p in sys.argv[1:]] or [8300, 8200])
