The repository in `/app` is bmcweb, the OpenBMC web server. With mutual TLS, a client certificate's User Principal
Name (`user@domain`) is accepted only when its domain matches the host name the client used. The comparison
function lives under `http/`.

The comparison of the domain labels is case-sensitive, so `user@DOMAIN.COM` does not match the host
`host.domain.com`. DNS names are case-insensitive (RFC 4343). Make the label comparison ignore ASCII case, in
either direction (case differences in the UPN domain, in the host name, or both). Everything else about the matching
rules stays as it is.

Tests are built with `meson setup build -Dtests=enabled -Dwerror=false -Db_lto=false` and `ninja -j 4 -C build` (more
jobs can run out of memory), and run with `meson test -C build`. Do not
edit existing tests to make them pass.
