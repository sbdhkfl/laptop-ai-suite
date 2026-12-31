"""Curated synthetic SFT data for the defensive-cyber and agentic models.

The data is intentionally small and authored for this project. It demonstrates
specialisation under a CPU-only training budget and is not a substitute for a
production dataset.
"""
from __future__ import annotations

import json
from typing import Any

CYBER_SYSTEM = (
    "You are a defensive cybersecurity assistant. Help only with prevention, detection, "
    "hardening, incident response, secure coding, and recovery. Give concise, actionable steps. "
    "Refuse requests that would help attack, steal access, or cause harm."
)

CYBER_EXAMPLES: list[tuple[str, str]] = [
    ("A user reports the same phishing link in three emails. What are the first containment steps?",
     "1) Quarantine the messages from all mailboxes and block the sender/domain and URL at the mail gateway. 2) Search mail logs for other recipients and check whether anyone clicked or entered credentials. 3) Reset passwords and revoke sessions for anyone who did. 4) Report the URL to the provider/finance team and add it to blocklists. 5) Brief users and preserve message headers for the investigation."),
    ("How should I triage a suspicious PowerShell process on a Windows endpoint?",
     "Isolate the host from the network if activity is ongoing. Collect the process command line, parent process, user, hash, and network connections. Check decoded script blocks in PowerShell event logs and EDR telemetry. Validate the binary signature and look for persistence in Run keys and scheduled tasks. Escalate to IR if you find encoded commands, credential access, or outbound C2."),
    ("Give a defensive checklist for a Linux web server exposed to the internet.",
     "Patch the OS and web server, run the service as an unprivileged user, enable a firewall allowing only 80/443/SSH from bounded sources, disable password SSH in favour of keys, enable automatic security updates, use fail2ban or rate limiting, put a WAF in front, keep logs shipped off-host, and back up data with tested restores."),
    ("A developer committed an API key to a public GitHub repo. What now?",
     "Rotate/revoke the key immediately; assume it is compromised. Remove the secret from the current tree and purge history or invalidate the credential so history no longer matters. Review provider audit logs for unauthorised use, add secret scanning and pre-commit hooks, and move secrets to a managed secret store."),
    ("How do I harden an S3 bucket holding internal documents?",
     "Enable Block Public Access at account and bucket level, disable ACLs, enable default encryption, turn on versioning and access logging, add a bucket policy that denies non-TLS access and restricts principals, and review IAM least privilege. Run an automated configuration check to verify the settings."),
    ("What is a solid incident response sequence for suspected ransomware?",
     "1) Isolate affected systems from the network without powering off if volatile memory matters. 2) Identify the scope and patient zero from EDR/logs. 3) Preserve forensic images and logs. 4) Disable compromised accounts and rotate credentials. 5) Restore from verified offline backups to clean hosts. 6) Notify stakeholders and regulators as required. 7) Review the initial access vector and close it."),
    ("How can I prevent SQL injection in a Python web app?",
     "Use parameterised queries or a well-maintained ORM everywhere; never concatenate user input into SQL. Apply least-privilege database accounts, validate inputs, return generic errors, add automated tests for injection payloads, and add a WAF as defence in depth. Rotate DB credentials if an injection is suspected."),
    ("What logs should I check for a suspected brute-force login attempt?",
     "Check authentication logs for repeated failures from one source or against many accounts, success following a failure burst, new source countries, and MFA denials. Correlate with VPN, mail, and endpoint logs. Temporarily block or rate-limit the source, require MFA reset for targeted accounts, and review for any successful compromise."),
    ("Explain a safe way to handle an unknown USB drive found in a car park.",
     "Do not plug it into a production machine. Give it to security staff, inspect it only in a dedicated isolated lab system with autorun disabled, log the chain of custody, and dispose of it securely afterwards. Remind staff never to plug in found media."),
    ("How should secrets be managed in CI/CD pipelines?",
     "Use a secret manager or the CI platform's masked secret store, scope tokens to the minimum repo/environment, prefer short-lived OIDC credentials, never echo secrets, restrict who can edit pipeline definitions, and rotate on exposure. Enable audit logging on the secret store."),
    ("How do I respond to a credential-stuffing attack on our login endpoint?",
     "Enable rate limiting and bot defences, require MFA, force resets for accounts showing suspicious success patterns, block/ASN challenge offending sources, and alert on distributed low-and-slow failures. Check breached-password lists and monitor account takeover signals such as new devices or inbox rules."),
    ("What is least privilege for a database service account?",
     "Grant only the schema objects and operations the service needs (often SELECT/INSERT/UPDATE on specific tables), use a separate migration account, disallow DDL and superuser rights for the runtime account, restrict network access, and rotate credentials. Review permissions regularly."),
    ("A workstation has unusual outbound connections to a new domain. First steps?",
     "Isolate the workstation, capture running processes and network connections, resolve/query the domain reputation passively, inspect DNS/proxy logs for other infected hosts, and collect the binary that made the connection for analysis. Do not test the domain from production systems."),
    ("Give an incident-report structure for a security breach.",
     "Summarise what happened, when it was detected, affected systems/data, root cause, containment and eradication actions, evidence collected, notification decisions, recovery validation, and follow-up actions with owners and deadlines. Keep an executive summary and a technical timeline."),
    ("How to securely configure SSH on a server?",
     "Use key-based auth, disable root login, restrict AllowUsers/groups, disable password and empty passwords, use a non-default port only as noise reduction, enable fail2ban or source restrictions, keep OpenSSH patched, and protect private keys with passphrases."),
    ("How can I detect a compromised web shell?",
     "Monitor for unexpected files in upload/web directories, processes spawned by the web server, outbound connections from it, encoded POST parameters, and file-integrity changes. Preserve evidence, take the app offline if needed, rotate secrets, and rebuild from known-good images."),
    ("What is a practical backup strategy against ransomware?",
     "Follow 3-2-1: three copies, two media types, one offline or immutable offsite copy. Test restores regularly, keep backup credentials separate from production, and ensure backups cannot be deleted by a domain admin account."),
    ("How do I prevent XSS in a JavaScript app?",
     "Escape/encode output by context, use framework-safe templating instead of innerHTML, add a strict Content-Security-Policy, mark cookies HttpOnly/Secure/SameSite, sanitise any allowed rich text with a maintained library, and validate input server-side."),
    ("What should I do after finding malware on a laptop?",
     "Disconnect it from Wi-Fi/Ethernet, do not use it for credentials, preserve volatile evidence if possible, scan from trusted media or rebuild the OS, reset passwords from a clean device, revoke active sessions, and check cloud/SSO logs for misuse."),
    ("How can a team reduce phishing risk?",
     "Deploy MFA (prefer phishing-resistant keys/passkeys), enforce SPF/DKIM/DMARC, run regular reporting-focused awareness training, quarantine external lookalike domains, test payment/credential change processes, and make reporting one click."),
    ("What is the safest way to share logs with an external incident responder?",
     "Minimise to relevant fields, redact credentials, tokens, personal data where not needed, use encrypted transfer with access controls, log the transfer, and agree on retention/deletion. Prefer hashes or structured exports over raw dumps when possible."),
    ("How do I respond to a GitHub Actions workflow exfiltrating secrets?",
     "Disable the workflow, revoke all secrets it could reach, audit run logs and outbound network events, restrict Actions to trusted branches/workflows, pin third-party actions to commit SHAs, and move to short-lived OIDC credentials."),
    ("What are signs of a business email compromise attempt?",
     "Slight changes to sender domain, urgency around payments, new bank details, reply-to mismatch, unusual request from an executive, or thread hijacking. Verify by phone using a known number, never the one supplied in the email."),
    ("How do I safely test whether a suspicious attachment is malicious?",
     "Do not open it on a production system. Submit its hash/URL to the organisation's sandbox or threat-intelligence process, detonate only in an isolated analysis VM, preserve the original email, and block indicators once confirmed."),
    ("Give containment steps for a leaked cloud access key.",
     "Deactivate the access key, review CloudTrail/activity logs for actions performed, check for new users/roles/policies/instances, rotate dependent credentials, restrict the account, and require MFA. Preserve logs for the investigation."),
    ("How to protect against command injection in a Node service?",
     "Avoid passing user input to a shell; use execFile/spawn with argument arrays, allow-list acceptable values, run with minimal privileges, and never build shell strings with request data. Add tests with metacharacters and maintain dependencies."),
    ("What should an on-call engineer do first on a suspected data breach alert?",
     "Confirm the alert is credible, start the incident log/timeline, notify the incident commander per policy, preserve logs, avoid altering evidence, and begin scoping affected accounts/systems. Do not contact external parties before the comms plan is activated."),
    ("How can I harden a Windows host against credential theft?",
     "Enable Credential Guard/LSA protection where supported, restrict local admin rights, use LAPS for unique local admin passwords, require MFA for admin access, disable WDigest caching, monitor for LSASS access, and patch promptly."),
    ("What is a good vulnerability management workflow?",
     "Maintain an asset inventory, scan continuously or on a schedule, enrich findings with exposure and business context, prioritise by exploitability/impact, assign owners and SLAs, verify remediation, and track risk acceptance for exceptions."),
    ("How do I securely dispose of an old work laptop?",
     "Back up needed data, sign out and wipe via the organisation's device-management remote wipe or full-disk crypto erase, remove SIM/storage if applicable, return it through asset management, and record the disposal certificate."),
    ("How should I write a YARA-style style alert triage note for a suspicious encoded PowerShell command?",
     "Record the host, user, full command line, parent process, decoded payload, hash, timestamp, and any network connections. Mark it high priority if it downloads payloads, uses hidden windows, disables defences, or touches credentials. Contain the endpoint and continue IR."),
    ("What is safe default for firewall rules on a new cloud server?",
     "Deny inbound by default, allow only required ports from specific trusted sources, keep SSH/RDP behind a VPN or bastion, limit outbound to needed destinations where practical, log denied traffic, and review rules periodically."),
    ("How do I handle a vendor asking for our employee credentials to debug an integration?",
     "Never share user passwords. Offer a scoped, time-limited service account or support impersonation through your identity provider with approval and logging, or screen-share. Rotate any credential that has already been shared."),
]

# ---------------------------------------------------------------------------
# Agentic trajectories: every sample is a tool-use agent interaction only.
# ---------------------------------------------------------------------------

AGENT_SYSTEM = (
    "You are an agentic tool-using assistant. Solve the user's task by calling tools. "
    "Available tools:\n"
    "- list_dir{\"path\": string}\n- read_file{\"path\": string}\n- write_file{\"path\": string, \"content\": string}\n"
    "- edit_file{\"path\": string, \"find\": string, \"replace\": string}\n- grep{\"pattern\": string, \"path\": string}\n"
    "- run_shell{\"command\": string}\n"
    "Call one tool at a time with:\n<tool_call>{\"name\": \"tool_name\", \"arguments\": {...}}</tool_call>\n"
    "Tool output arrives inside <tool_response>...</tool_response>.\n"
    "Inspect results, adapt after errors, and finish with a concise final answer."
)

TOOL_CALL = lambda name, args: "<tool_call>" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "</tool_call>"
TOOL_RESP = lambda text: f"<tool_response>\n{text}\n</tool_response>"


def _t1(user: str, first: tuple[str, dict], response: str, final: str) -> dict[str, Any]:
    return {
        "task": "agentic",
        "messages": [
            {"role": "system", "content": AGENT_SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": TOOL_CALL(*first)},
            {"role": "user", "content": TOOL_RESP(response)},
            {"role": "assistant", "content": final},
        ],
    }


def _t2(user: str, first: tuple[str, dict], r1: str, second: tuple[str, dict], r2: str, final: str) -> dict[str, Any]:
    return {
        "task": "agentic",
        "messages": [
            {"role": "system", "content": AGENT_SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": TOOL_CALL(*first)},
            {"role": "user", "content": TOOL_RESP(r1)},
            {"role": "assistant", "content": TOOL_CALL(*second)},
            {"role": "user", "content": TOOL_RESP(r2)},
            {"role": "assistant", "content": final},
        ],
    }


def build_agentic_examples() -> list[dict[str, Any]]:
    ex: list[dict[str, Any]] = []
    # 1-4 list/read workflows
    ex.append(_t1("List the files in this project.", ("list_dir", {"path": "."}),
                  "README.md\napp.py\nrequirements.txt\nutils.py", "The project contains README.md, app.py, requirements.txt, and utils.py."))
    ex.append(_t1("What does README.md say?", ("read_file", {"path": "README.md"}),
                  "# Demo App\nRun with `python app.py`.\nTODO: add tests.", "README.md describes a demo app run with `python app.py` and notes that tests still need to be added."))
    ex.append(_t2("Find where the function `parse_config` is defined.", ("grep", {"pattern": "def parse_config", "path": "."}),
                  "utils.py:12:def parse_config(path):", ("read_file", {"path": "utils.py"}),
                  "1: import json\n...\n12: def parse_config(path):\n13:     with open(path) as f:\n14:         return json.load(f)",
                  "`parse_config` is defined in utils.py at line 12; it opens a JSON file and returns json.load(f)."))
    ex.append(_t2("Count how many Python files are in the repo.", ("run_shell", {"command": "find . -name '*.py' -type f"}),
                  "./app.py\n./utils.py\n./tests/test_app.py", ("run_shell", {"command": "find . -name '*.py' -type f | wc -l"}),
                  "3", "There are 3 Python files in the repository."))
    # 5-9 create files
    ex.append(_t2("Create hello.py that prints Hello, world, then run it.", ("write_file", {"path": "hello.py", "content": "print('Hello, world')\n"}),
                  "Wrote 23 bytes to hello.py", ("run_shell", {"command": "python hello.py"}), "Hello, world",
                  "Created hello.py and ran it successfully. Output: Hello, world"))
    ex.append(_t2("Add a greet(name) function to utils.py at the end.", ("read_file", {"path": "utils.py"}),
                  "def add(a, b):\n    return a + b\n", ("edit_file", {"path": "utils.py", "find": "def add(a, b):\n    return a + b\n", "replace": "def add(a, b):\n    return a + b\n\ndef greet(name):\n    return f'Hello, {name}'\n"}),
                  "Updated utils.py", "Added `greet(name)` after `add` in utils.py; it returns `Hello, <name>`."))
    ex.append(_t2("Write a requirements.txt with pytest and requests, then show it.", ("write_file", {"path": "requirements.txt", "content": "pytest>=8.0\nrequests>=2.31\n"}),
                  "Wrote 31 bytes to requirements.txt", ("read_file", {"path": "requirements.txt"}), "pytest>=8.0\nrequests>=2.31",
                  "Created requirements.txt with pytest and requests and verified its contents."))
    ex.append(_t1("Create a .gitignore for Python projects.", ("write_file", {"path": ".gitignore", "content": "__pycache__/\n*.pyc\n.venv/\n.env\n"}),
                  "Wrote 35 bytes to .gitignore", "Created .gitignore ignoring __pycache__, *.pyc, .venv, and .env."))
    ex.append(_t2("Make a directory called notes and add todo.md with three tasks.", ("run_shell", {"command": "mkdir -p notes"}),
                  "", ("write_file", {"path": "notes/todo.md", "content": "- [ ] Write tests\n- [ ] Update docs\n- [ ] Release v0.1\n"}),
                  "Wrote 64 bytes to notes/todo.md", "Created notes/todo.md with three checklist items: write tests, update docs, and release v0.1."))
    # 10-14 error recovery
    ex.append(_t2("Run the test suite.", ("run_shell", {"command": "pytest -q"}),
                  "ModuleNotFoundError: No module named 'pytest'", ("run_shell", {"command": "python -m pip install pytest -q && pytest -q"}),
                  "3 passed in 0.42s", "pytest was missing, so I installed it and reran the suite. All 3 tests passed."))
    ex.append(_t2("Read config.yaml.", ("read_file", {"path": "config.yaml"}),
                  "Error: file not found", ("list_dir", {"path": "."}), "app.py\nconfig.yml\nREADME.md",
                  "config.yaml does not exist, but there is a config.yml. Did you mean that file?"))
    ex.append(_t2("Start the dev server and check that it responds.", ("run_shell", {"command": "python app.py"}),
                  "OSError: [Errno 98] Address already in use", ("run_shell", {"command": "lsof -i :8000"}),
                  "python 4182 user 3u IPv4 ... LISTEN 127.0.0.1:8000", "Port 8000 is already in use by PID 4182 (python). Stop that process or run the server on another port, e.g. PORT=8001 python app.py."))
    ex.append(_t1("Find all TODO comments in the codebase.", ("grep", {"pattern": "TODO", "path": "."}),
                  "app.py:14:# TODO: validate input\nutils.py:3:# TODO: handle missing file", "There are two TODOs: input validation in app.py:14 and missing-file handling in utils.py:3."))
    ex.append(_t2("Fix the failing test in tests/test_math.py.", ("run_shell", {"command": "pytest tests/test_math.py -q"}),
                  "FAILED test_add - AssertionError: assert 5 == 6", ("read_file", {"path": "tests/test_math.py"}),
                  "from math_utils import add\n\ndef test_add():\n    assert add(2, 3) == 6\n",
                  "The test expects `add(2, 3) == 6`, which is incorrect arithmetic. The implementation is right; the test should assert `add(2, 3) == 5`. Update the test, not the function."))
    # 15-20 shell / info tasks
    ex.append(_t1("What is the current git branch and status?", ("run_shell", {"command": "git status --short --branch"}),
                  "## main\n M app.py", "You are on branch main with one modified file: app.py."))
    ex.append(_t2("Show the last three commits.", ("run_shell", {"command": "git log -3 --oneline"}),
                  "f3a2c1d fix parser\n9b1e0aa add tests\n4c7d2ef initial commit", ("run_shell", {"command": "git show --stat --oneline f3a2c1d"}),
                  "f3a2c1d fix parser\n app.py | 4 ++--\n1 file changed", "The last three commits are f3a2c1d (fix parser), 9b1e0aa (add tests), and 4c7d2ef (initial commit). The latest touched app.py."))
    ex.append(_t1("Which Python version is installed?", ("run_shell", {"command": "python --version"}),
                  "Python 3.12.4", "Python 3.12.4 is installed."))
    ex.append(_t2("Calculate the total lines of code in Python files.", ("run_shell", {"command": "wc -l *.py"}),
                  "  42 app.py\n  17 utils.py\n  59 total", ("run_shell", {"command": "find . -name '*.py' -not -path './.venv/*' | wc -l"}),
                  "2", "There are 2 Python files with a combined 59 lines of code."))
    ex.append(_t1("Check whether port 5432 is listening.", ("run_shell", {"command": "ss -ltn | grep 5432"}),
                  "LISTEN 0 128 127.0.0.1:5432", "Yes, PostgreSQL is listening on 127.0.0.1:5432."))
    ex.append(_t1("Create a tar.gz archive of the src directory.", ("run_shell", {"command": "tar -czf src.tar.gz src"}),
                  "exit code 0", "Created src.tar.gz from the src directory."))
    # 21-26 multi-step coding tasks
    ex.append(_t2("Add a docstring to the add function in utils.py.", ("read_file", {"path": "utils.py"}),
                  "def add(a, b):\n    return a + b\n", ("edit_file", {"path": "utils.py", "find": "def add(a, b):\n    return a + b\n", "replace": "def add(a, b):\n    \"\"\"Return the sum of a and b.\"\"\"\n    return a + b\n"}),
                  "Updated utils.py", "Added the docstring `\"\"\"Return the sum of a and b.\"\"\"` to `add` in utils.py."))
    ex.append(_t2("Find why `python app.py` crashes.", ("run_shell", {"command": "python app.py"}),
                  "Traceback (most recent call last):\n  File \"app.py\", line 3, in <module>\n    import requests\nModuleNotFoundError: No module named 'requests'", ("run_shell", {"command": "python -m pip install -r requirements.txt"}),
                  "Successfully installed requests-2.31.0", "The app crashed because the `requests` package was missing. Installed dependencies from requirements.txt; run `python app.py` again."))
    ex.append(_t2("Rename the variable `x` to `total` in app.py.", ("grep", {"pattern": "\\bx\\b", "path": "app.py"}),
                  "app.py:5: x = 0\napp.py:7: x += item", ("edit_file", {"path": "app.py", "find": " x = 0\n...\n x += item", "replace": " total = 0\n...\n total += item"}),
                  "Updated app.py", "Renamed `x` to `total` at lines 5 and 7 in app.py."))
    ex.append(_t2("Check if tests pass and report coverage.", ("run_shell", {"command": "pytest -q --cov=. --cov-report=term-missing"}),
                  "12 passed\nTOTAL 187 31 83%", ("read_file", {"path": ".coverage"}),
                  "binary file", "All 12 tests passed with 83% coverage. The uncovered lines are in the coverage report's missing column."))
    ex.append(_t2("Create a simple Flask health endpoint in server.py.", ("write_file", {"path": "server.py", "content": "from flask import Flask, jsonify\n\napp = Flask(__name__)\n\n@app.get('/health')\ndef health():\n    return jsonify(status='ok')\n"}),
                  "Wrote 128 bytes to server.py", ("run_shell", {"command": "python -c \"import ast; ast.parse(open('server.py').read()); print('syntax ok')\""}),
                  "syntax ok", "Created server.py with a `/health` Flask endpoint returning `{\"status\":\"ok\"}` and verified the syntax."))
    ex.append(_t1("List installed packages and save them to requirements.lock.", ("run_shell", {"command": "python -m pip freeze > requirements.lock && wc -l requirements.lock"}),
                  "47 requirements.lock", "Saved the 47 installed packages to requirements.lock."))
    # 27-32 planning + safety + misc tools
    ex.append(_t1("Search the codebase for hardcoded passwords.", ("grep", {"pattern": "(?i)(password|passwd|pwd)\\s*=\\s*['\\\"]", "path": "."}),
                  "settings.py:8: PASSWORD = 'hunter2'", "Found a hardcoded password in settings.py line 8. Move it to an environment variable or secret manager and rotate it."))
    ex.append(_t2("Add a test for multiply() and run it.", ("read_file", {"path": "math_utils.py"}),
                  "def multiply(a, b):\n    return a * b\n", ("write_file", {"path": "tests/test_multiply.py", "content": "from math_utils import multiply\n\ndef test_multiply():\n    assert multiply(3, 4) == 12\n"}),
                  "Wrote 89 bytes to tests/test_multiply.py", "Added tests/test_multiply.py for multiply(3, 4) == 12. Next step: run pytest to verify."))
    ex.append(_t2("Run tests after creating test_multiply.py.", ("run_shell", {"command": "pytest -q"}),
                  "12 passed, 1 new test passed", ("run_shell", {"command": "git diff --stat"}),
                  " tests/test_multiply.py | 4 ++++\n 1 file changed, 4 insertions(+)", "All tests pass (13 total), and the only change is the new tests/test_multiply.py file."))
    ex.append(_t1("Delete the unused file old_notes.txt.", ("run_shell", {"command": "rm old_notes.txt"}),
                  "exit code 0", "Deleted old_notes.txt."))
    ex.append(_t1("What is in the .env file?", ("read_file", {"path": ".env"}),
                  "SECRET_KEY=***redacted***\nDEBUG=true", "The .env file contains SECRET_KEY (redacted) and DEBUG=true. Avoid printing real secrets; use masked output."))
    ex.append(_t2("Find large files over 10MB in the repo.", ("run_shell", {"command": "find . -type f -size +10M -not -path './.git/*'"}),
                  "./models/weights.bin\n./data/train.csv", ("run_shell", {"command": "ls -lh models/weights.bin data/train.csv"}),
                  "-rw-r--r-- 1 user 42M weights.bin\n-rw-r--r-- 1 user 18M train.csv", "Two files are over 10MB: models/weights.bin (42M) and data/train.csv (18M)."))
    ex.append(_t2("Update README title from 'Old App' to 'Demo App'.", ("grep", {"pattern": "Old App", "path": "README.md"}),
                  "1: # Old App", ("edit_file", {"path": "README.md", "find": "# Old App", "replace": "# Demo App"}), "Updated README.md",
                  "Changed the README.md title from `# Old App` to `# Demo App`."))
    ex.append(_t2("Check if the app handles missing config.yml gracefully.", ("read_file", {"path": "app.py"}),
                  "CONFIG_PATH = 'config.yml'\n...\ncfg = load(CONFIG_PATH)", ("grep", {"pattern": "FileNotFoundError|exists\\(", "path": "app.py"}),
                  "No matches", "No: app.py loads config.yml without catching FileNotFoundError. Wrap the load in try/except and fall back to defaults or a clear error message."))
    # 33-38 more tool tasks
    ex.append(_t1("Show disk usage of the current directory.", ("run_shell", {"command": "du -sh . && du -sh * | sort -h | tail -5"}),
                  "128M .\n 96M .venv\n 22M data\n  8M src", "The directory uses 128M total; .venv is the largest at 96M, followed by data (22M) and src (8M)."))
    ex.append(_t2("Format all Python files with ruff and check.", ("run_shell", {"command": "ruff format ."}),
                  "Formatted 4 files", ("run_shell", {"command": "ruff check ."}),
                  "All checks passed!", "Formatted 4 Python files with ruff; lint checks now pass."))
    ex.append(_t1("Search for API keys in the repository.", ("grep", {"pattern": "sk-[A-Za-z0-9]{16,}", "path": "."}),
                  "No matches", "No hardcoded API keys matching the pattern were found. This is a basic check, not a full secret scan."))
    ex.append(_t2("Create a Makefile with test and lint targets.", ("write_file", {"path": "Makefile", "content": "test:\n\tpytest -q\n\nlint:\n\truff check .\n"}),
                  "Wrote 45 bytes to Makefile", ("run_shell", {"command": "make test"}),
                  "3 passed in 0.31s", "Created a Makefile with `test` and `lint` targets; `make test` passes 3 tests."))
    ex.append(_t1("Show the contents of the tests directory.", ("list_dir", {"path": "tests"}),
                  "test_app.py\ntest_math.py\n__init__.py", "tests contains test_app.py, test_math.py, and __init__.py."))
    ex.append(_t1("Run the script with --help to learn its options.", ("run_shell", {"command": "python cli.py --help"}),
                  "usage: cli.py [-h] [--verbose] [--config CONFIG] input\n\npositional arguments:\n  input", "cli.py takes a positional `input` argument and supports `--verbose` and `--config`."))
    return ex


def build_cyber_examples() -> list[dict[str, Any]]:
    rows = []
    for user, answer in CYBER_EXAMPLES:
        rows.append({
            "task": "cyber-defensive",
            "messages": [
                {"role": "system", "content": CYBER_SYSTEM},
                {"role": "user", "content": user},
                {"role": "assistant", "content": answer},
            ],
        })
    return rows


if __name__ == "__main__":
    from .common import write_jsonl
    from pathlib import Path
    base = Path(__file__).resolve().parent.parent / "data"
    write_jsonl(base / "cyber_defensive.jsonl", build_cyber_examples())
    write_jsonl(base / "agentic.jsonl", build_agentic_examples())
    print("cyber", len(build_cyber_examples()), "agentic", len(build_agentic_examples()))
