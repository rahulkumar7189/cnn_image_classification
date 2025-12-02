# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 1.0.x   | :white_check_mark: |
| < 1.0   | :x:                |

## Reporting a Vulnerability

To report a security vulnerability, please email security@example.com. We will respond within 48 hours.

## Security Measures

### Input Validation
- All image inputs are validated for format and dimensions before processing.
- File paths are sanitized to prevent directory traversal attacks.

### Secrets Management
- Sensitive information such as API keys and credentials should be stored in environment variables.
- `.env` files are excluded from version control.

### Dependency Management
- Dependencies are regularly audited for vulnerabilities using `pip-audit` or similar tools.
- We strive to keep all libraries up to date.

### Logging
- Error logs are maintained to monitor for suspicious activities or failures.
- Sensitive data is never logged.
