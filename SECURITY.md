# Security Policy

## Supported versions

The project is pre-1.0. Security fixes are applied to the latest `0.1.x` release and `main`.

| Version | Supported |
|---------|-----------|
| 0.1.x   | Yes       |
| < 0.1   | No        |

## Reporting a vulnerability

Please report security issues privately. Do **not** open a public GitHub issue for a vulnerability.

Email **himanshumisra1990@gmail.com** with:

- a description of the issue and its impact,
- steps to reproduce (a proof of concept if possible),
- affected component (core library, CLI, Studio API, or frontend) and version/commit.

You can expect an acknowledgement within a few business days and a status update as we investigate. Once a fix is available we will coordinate disclosure and credit you if you wish.

## Scope and notes

- **Model artifacts are untrusted input.** Manifests can point at remote repositories and local files, and converted weights come from third parties. Run conversions in an environment you control and treat downloaded weights and generated artifacts as untrusted.
- The Studio API is intended for **local / trusted-network use**. It ships without authentication and keeps job state in memory; do not expose it directly to the public internet.
- Conversions run as isolated subprocesses, but they execute model and library code — only convert sources you trust.
