# Security policy

## Report a problem privately

Report a security problem through GitHub's private vulnerability reporting, not in a public issue: on the
repository's **Security** tab, choose **Report a vulnerability**
([the form](https://github.com/nabil-ettehadi/medical-claims-intake-agent/security/advisories/new)).
Say what you found, how to reproduce it, and what it affects. Never put real patient data, protected health
information (PHI) or an API key in a report.

## What counts

For example:

- a claim file that makes the agent run code, or read, write or remove files outside what it is given;
- a way for the API key to be shown on screen or written to a file;
- a value read from a claim shown on screen (the command shows only file names, box names and counts);
- a dependency with a known vulnerability that affects the agent.

The agent is not certified to handle PHI ([Scope and intended use](README.md#scope-and-intended-use)).
Whether a deployment may handle it depends on where it runs, and on agreements such as a Business Associate
Agreement (BAA) with the LLM API provider.

## Supported versions

The latest version on the `main` branch.
