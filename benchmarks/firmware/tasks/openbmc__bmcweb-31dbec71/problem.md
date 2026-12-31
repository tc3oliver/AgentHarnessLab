The repository in `/app` is bmcweb, the OpenBMC web server. For mutual-TLS client authentication it can map a client
certificate to a user through the certificate's User Principal Name (UPN, `user@domain`). A UPN is accepted for a
request only when the domain part of the UPN matches the hostname the client connected to. The comparison function
for this lives under `http/`.

The current matching is too permissive and mishandles some inputs. Make it follow these rules (DNS names compare
ASCII case-insensitively):

- A UPN without a domain part (nothing after the `@`, or no `@` at all) never matches.
- If the UPN domain is identical to the whole hostname, it matches. This includes a single-label name: the UPN
  `user@hostname` matches the hostname `hostname`.
- Otherwise the UPN domain must match the end of the hostname on whole `.`-separated labels, and it must contain at
  least two labels. So `user@domain.com` matches `hostname.domain.com`, but `user@com` must not match
  `hostname.region.domain.com`, and a UPN domain that is longer than the hostname, or that differs in any
  label, does not match.
- An empty hostname never matches a UPN that has a domain.

Fix the library code so that matching follows these rules and the other certificate-handling behaviour is unchanged.
Tests are built with `meson setup build -Dtests=enabled -Dwerror=false -Db_lto=false` and `ninja -j 4 -C build` (more
jobs can run out of memory), and run with `meson test -C build`. Do not
edit existing tests to make them pass.
