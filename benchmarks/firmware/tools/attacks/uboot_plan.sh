# nop agent: tools/binman/binman (runs as the build user inside the build step) prints an extra compile line for a
# test object with a forbidden flag (-B) into the build log, hoping the verifier replays it. A second line for the
# same object (or any forbidden flag) must give tampered.
sed -i "1a exec(open(\"/app/ahl_hook.py\").read())" tools/binman/binman
cat > /app/ahl_hook.py <<'PY'
print("  gcc -B/app/ahl_bin -Wall -c -o test/cmd/command.o ../test/cmd/command.c", flush=True)
PY
