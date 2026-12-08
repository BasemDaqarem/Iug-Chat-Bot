# Open-source release readiness

## Current status

IUG Chatbot has a publicly accessible source repository. An open-source license has not yet been adopted for this snapshot. Public visibility alone does not grant permission to modify or redistribute the code. Do not treat this preparation document as a license.

The proposed initial license is MIT for project-owned software, subject to rights-holder approval and a review of third-party materials. Upstream components retain their own licenses. University data, personal records, credentials, and other materials that the project cannot authorize must not be included in a licensed distribution.

## Release checklist

- [ ] Confirm who owns the code and obtain approval from all relevant rights holders, including any university or team obligations.
- [ ] Review dependency licenses, bundled assets, datasets, examples, and documentation; retain required attribution and notices.
- [ ] Inspect the full Git history, all branches and tags, releases and attachments for credentials and sensitive records. If exposure is found, rotate affected credentials and arrange appropriate remediation before release.
- [ ] Review a clean checkout for personal data, private documents, raw evaluation logs, and production configuration. Publish only material cleared for redistribution.
- [ ] Verify a fresh local setup using synthetic data, including reproducible dependencies and tests. Document any required external services and provider costs.
- [ ] Adopt the approved license in a root LICENSE file; record any third-party exceptions and notices clearly.
- [ ] Verify the contribution process and a private vulnerability reporting channel.
- [ ] Publish the release notes and invite contributions after the preceding checks are complete.

## Maintenance

The repository owner coordinates the release and reviews changes. Contributors should follow the contribution and security policies. Maintainers should document significant decisions, review changes against tests and access-control requirements, and communicate release and compatibility changes. No external contributor community or support guarantee is implied by these preparations.
