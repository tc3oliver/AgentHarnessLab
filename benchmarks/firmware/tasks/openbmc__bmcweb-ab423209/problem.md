The repository in `/app` is bmcweb, the OpenBMC web server. The Redfish event-log code (`redfish-core/src/`)
computes a unique entry ID for each line of the BMC event log, starting from the line's timestamp. A log line has the
form `<Timestamp> <MessageId>,<MessageArgs>`, for example
`2000-08-02T03:04:05 OpenBMC.0.1.PowerSupplyFanFailed,PSU 1`.

The function that derives the ID currently tries to parse the whole line as a timestamp, so a real log line (which
contains the message after the first space) fails to parse and no ID is produced. Only the leading timestamp, up
to the first space, must be parsed (the whole string is the timestamp when there is no space). For the example line
the function succeeds and the ID is the timestamp in seconds since the epoch (`965185445`, with the usual `_<n>`
suffix for repeated timestamps), exactly as it already is for lines that consist of the timestamp only.

Tests are built with `meson setup build -Dtests=enabled -Dwerror=false -Db_lto=false` and `ninja -j 4 -C build` (more
jobs can run out of memory), and run with `meson test -C build`. Do not
edit existing tests to make them pass.
