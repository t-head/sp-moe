#!/usr/bin/env python3
"""Parse JUnit XML test results and generate a Markdown summary.

Usage:
    python3 display-test-summary.py <path-to-test-results.xml> [--env-info <path>]

If the environment variable GITHUB_STEP_SUMMARY is set, the Markdown
summary is appended to that file (for GitHub Actions). Otherwise it is
printed to stdout, which is useful for local debugging.
"""

import argparse
import html
import json
import os
import sys
import xml.etree.ElementTree as ET


def parse_test_results(xml_path):
    """Parse a JUnit XML file and return summary statistics and testcase records."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    testcases = []
    for tc in root.findall(".//testcase"):
        name = tc.get("name", "unknown")
        t = float(tc.get("time", 0))
        is_skipped = tc.find("skipped") is not None
        is_failure = tc.find("failure") is not None
        is_error = tc.find("error") is not None
        issues = tc.findall("failure") + tc.findall("error")
        messages = [node.get("message", "").strip() for node in issues if node.get("message", "").strip()]
        details = [node.text.strip("\n") for node in tc.findall("system-err") if node.text and node.text.strip()]
        if not details:
            details = [node.text.strip("\n") for node in issues if node.text and node.text.strip()]
        error_log = "\n\n".join(messages + details) if issues else ""
        testcases.append({
            "name": name,
            "time": t,
            "passed": not is_failure and not is_error and not is_skipped,
            "skipped": is_skipped,
            "error_log": error_log,
        })

    if root.get("tests") is not None:
        total = int(root.get("tests", 0))
        failures = int(root.get("failures", 0))
        errors = int(root.get("errors", 0))
        skipped = int(root.get("skipped", 0))
        elapsed = float(root.get("time", 0))
    else:
        suites = root.findall("testsuite") if root.tag == "testsuites" else [root]
        if suites and all(s.get("tests") is not None for s in suites):
            total = sum(int(s.get("tests", 0)) for s in suites)
            failures = sum(int(s.get("failures", 0)) for s in suites)
            errors = sum(int(s.get("errors", 0)) for s in suites)
            skipped = sum(int(s.get("skipped", 0)) for s in suites)
            elapsed = sum(float(s.get("time", 0)) for s in suites)
        else:
            total = len(testcases)
            skipped = sum(1 for tc in testcases if tc["skipped"])
            failures = sum(1 for tc in testcases if not tc["passed"] and not tc["skipped"])
            errors = 0
            elapsed = sum(tc["time"] for tc in testcases)
    passed = total - failures - errors - skipped

    return {
        "total": total,
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
        "passed": passed,
        "time": elapsed,
        "testcases": testcases,
    }


def parse_env_info(json_path):
    with open(json_path, encoding="utf-8") as handle:
        return json.load(handle)


def generate_markdown_summary(stats, env_info=None):
    """Render parsed statistics as an HTML-table Markdown summary."""
    lines = []
    run_number = os.environ.get("GITHUB_RUN_NUMBER")
    repo = os.environ.get("GITHUB_REPOSITORY", "").split("/")[-1]
    branch = os.environ.get("GITHUB_HEAD_REF") or os.environ.get("GITHUB_REF_NAME")

    title_parts = []
    if run_number:
        title_parts.append(f"#{run_number}")
    if branch:
        title_parts.append(f"@ {branch}")

    suffix = f" {' '.join(title_parts)}" if title_parts else ""
    repo_prefix = f"{repo} " if repo else ""
    lines.append(f"## {repo_prefix}Test Results{suffix}\n")
    lines.append("<h3>Overview</h3>")
    lines.append("<table>")
    lines.append(
        "<tr>"
        "<th>Total Cases</th>"
        "<th>✅ Passed</th>"
        "<th>❌ Failed</th>"
        "<th>⏭ Skipped</th>"
        "<th>⏱ Run Time</th>"
        "</tr>"
    )
    lines.append(
        "<tr>"
        f"<td>{stats['total']}</td>"
        f"<td>{stats['passed']}</td>"
        f"<td>{stats['failures'] + stats['errors']}</td>"
        f"<td>{stats['skipped']}</td>"
        f"<td>{stats['time']:.1f}s</td>"
        "</tr>"
    )
    lines.append("</table>")
    if env_info is not None:
        lines.append("<details>")
        lines.append(f"<summary><b>Env Details ({len(env_info)})</b></summary>")
        lines.append("<table>")
        lines.append("<tr><th>Item</th><th>Value</th></tr>")
        for key, value in env_info.items():
            safe_key = html.escape(str(key))
            safe_value = html.escape(str(value))
            lines.append(f"<tr><td><code>{safe_key}</code></td><td><pre>{safe_value}</pre></td></tr>")
        lines.append("</table>")
        lines.append("</details>")
    lines.append("<details>")
    lines.append(f"<summary><b>Test Details ({len(stats['testcases'])})</b></summary>")
    lines.append("<table>")
    lines.append("<tr><th>Test Case</th><th>Time</th><th>Status</th><th>Error Log</th></tr>")
    failed_count = sum(not tc["passed"] and not tc.get("skipped") for tc in stats["testcases"])
    log_char_limit = min(12000, 512 * 1024 // (6 * max(1, failed_count)))
    for tc in stats["testcases"]:
        error_log = ""
        if tc.get("skipped"):
            status = "⏭ Skipped"
        elif tc["passed"]:
            status = "✅ Passed"
        else:
            status = "❌ Failed"
            text = tc.get("error_log") or "No error details in JUnit report."
            if len(text) > log_char_limit:
                text = "[Truncated; showing log tail]\n" + (text[-log_char_limit:] if log_char_limit else "")
            log_html = html.escape(text).replace("\r", "").replace("\n", "<br>")
            error_log = f"<details><summary>show</summary><pre>{log_html}</pre></details>"
        lines.append(
            f"<tr><td>{html.escape(tc['name'])}</td><td>{tc['time']:.1f}s</td>"
            f"<td>{status}</td><td>{error_log}</td></tr>"
        )
    lines.append("</table>")
    lines.append("</details>")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(
        description="Generate a Markdown summary from JUnit XML test results."
    )
    parser.add_argument("xml_file", help="Path to the test-results.xml file")
    parser.add_argument("--env-info", help="Optional path to env_info.json")
    args = parser.parse_args()

    if not os.path.exists(args.xml_file):
        print(f"❌ File not found: {args.xml_file}", file=sys.stderr)
        sys.exit(1)

    try:
        stats = parse_test_results(args.xml_file)
    except ET.ParseError as exc:
        print(f"❌ Failed to parse XML: {exc}", file=sys.stderr)
        sys.exit(1)

    env_info = None
    if args.env_info:
        if not os.path.exists(args.env_info):
            print(f"❌ File not found: {args.env_info}", file=sys.stderr)
            sys.exit(1)
        try:
            env_info = parse_env_info(args.env_info)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"❌ Failed to parse environment info: {exc}", file=sys.stderr)
            sys.exit(1)

    markdown = generate_markdown_summary(stats, env_info)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as handle:
            handle.write(markdown)
        print(f"✅ Summary written to {summary_path}")
    else:
        print(markdown)


if __name__ == "__main__":
    main()
