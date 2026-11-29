# Security Policy

## Supported versions

Only the latest release on `main` receives fixes.

## Important: distributed mode is trust-based

PyFlow's TCP workers receive **pickled tasks**, and unpickling executes arbitrary code. Frames
are authenticated with an HMAC token, which prevents unauthenticated peers from submitting
work, but anyone who holds the token can run code on every worker.

- Run workers only on networks and hosts you trust.
- Use a long, random `--token` and never reuse it.
- Do not expose worker ports to the internet.

## Reporting a vulnerability

Please **do not open a public issue** for security problems. Use GitHub's
[private vulnerability reporting](../../security/advisories/new) ("Security" tab, then
"Report a vulnerability"). Include a description, affected version, and a reproduction.

We aim to acknowledge reports within 7 days and to publish a fix or mitigation as soon as is
practical. This is a volunteer project, so timelines are best-effort.
