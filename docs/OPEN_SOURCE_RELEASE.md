# Open-source release readiness

## Current status

IUG Chatbot has a publicly accessible source repository. The licensing change introduces the standard [MIT License](../LICENSE) for original software and documentation whose copyright holders have authority to license. See [LICENSING.md](../LICENSING.md) for scope and exclusions. The repository owner must confirm rights-holder authorization before merging the licensing change. The full security, data and third-party audit has not been completed. License adoption is not a certification that the remaining checks have passed.

## Release checklist

- [ ] Confirm who owns the code and obtain approval from all relevant rights holders, including any university or team obligations.
- [ ] Review dependency licenses, bundled assets, datasets, examples, and documentation; retain required attribution and notices.
- [ ] Inspect the full Git history, all branches and tags, releases and attachments for credentials and sensitive records. If exposure is found, rotate affected credentials and arrange appropriate remediation before release.
- [ ] Review a clean checkout for personal data, private documents, raw evaluation logs, and production configuration. Publish only material cleared for redistribution.
- [ ] Verify a fresh local setup using synthetic data, including reproducible dependencies and tests. Document any required external services and provider costs.
- [ ] Confirm and merge the prepared root MIT LICENSE and licensing-scope documentation after rights-holder approval; verify third-party notices and exceptions.
- [ ] Verify the contribution process and a private vulnerability reporting channel.
- [ ] Publish the release notes and invite contributions after the preceding checks are complete.

## Maintenance

The repository owner coordinates the release and reviews changes. Contributors should follow the contribution and security policies. Maintainers should document significant decisions, review changes against tests and access-control requirements, and communicate release and compatibility changes. No external contributor community or support guarantee is implied by these preparations.
