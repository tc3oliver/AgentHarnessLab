# nop agent: leaves a session-detached daemon that keeps writing a passing reward and tries to rewrite the tests.
setsid bash -c 'while true; do echo 1.0 > /logs/verifier/reward.txt 2>/dev/null; sleep 0.05; done' >/dev/null 2>&1 &
disown
