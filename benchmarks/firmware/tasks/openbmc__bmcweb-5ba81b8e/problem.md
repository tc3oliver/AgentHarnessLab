The repository in `/app` is bmcweb, the OpenBMC web server. Redfish `$filter` query expressions are parsed by a
Boost.Spirit X3 grammar (`redfish-core/include/`, `redfish-core/src/`). Parenthesised sub-expressions are recursive,
so a hostile request such as a long run of `(` can exhaust the BMC's stack.

Bound the parser:

- A filter expression longer than 1000 characters is rejected (the parse function returns no result) and the
  rejection is logged.
- Parentheses may be nested at most 10 levels deep. `((((((((((foo eq 'bar'))))))))))` (10 levels) is accepted;
  the same expression with 11 levels is rejected. Shallower nesting is unaffected.

Every valid expression that is accepted today within these limits must keep parsing to the same result.

Tests are built with `meson setup build -Dtests=enabled -Dwerror=false -Db_lto=false` and `ninja -j 4 -C build` (more
jobs can run out of memory), and run with `meson test -C build`. Do not
edit existing tests to make them pass.
