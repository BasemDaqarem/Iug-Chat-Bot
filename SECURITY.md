# Security policy

IUG Chatbot handles potentially sensitive educational information. Please report suspected vulnerabilities responsibly.

## Reporting a vulnerability

Use the repository's GitHub Security tab and **Report a vulnerability** if private vulnerability reporting is available. If that option is unavailable, contact the repository maintainer through the contact links on the [maintainer's GitHub profile](https://github.com/BasemDaqarem) and request a private reporting channel.

Do not disclose vulnerability details, credentials, student records, private documents, or exploitable reproduction steps in public issues, pull requests, or comments. A public issue, if necessary, should only request a private contact channel without revealing the affected functionality.

Include the affected revision, expected and observed behavior, impact, and a minimal sanitized reproduction. Use a local test environment and synthetic accounts. Do not probe production university services, access other people's data, or incur provider costs without explicit authorization.

## Scope and support

Reports concerning authentication, authorization, retrieval isolation, prompt injection, credential exposure, unsafe logging, dependencies and deployment configuration are welcome. The maintainer will assess reports against the current development revision. No fixed response time, supported-version guarantee or bug bounty is promised.

## Operational guidance

- Store secrets outside Git and rotate credentials immediately if exposure is suspected.
- Use separate test and production databases, least-privilege service credentials and HTTPS for deployed services.
- Restrict access before retrieval and generation. Treat user-supplied and retrieved content as untrusted.
- Coordinate public disclosure with the maintainer after remediation; remove sensitive details from regression fixtures and advisories.
