#!/usr/bin/env python3
"""Run SP-MoE functional test commands from a caselist and emit JUnit XML."""

import argparse
import codecs
import os
import re
import selectors
import signal
import subprocess
import sys
import time

import psutil
from junit_xml import TestCase, TestSuite

OUTPUT_XML = "test-results.xml"
DEFAULT_TIMEOUT_SECONDS = 2 * 3600
ERROR_LOG_TAIL_LINES = 50
ERROR_LOG_MAX_LINE_CHARS = 500
KERNEL_KEYWORD_RE = re.compile(r"fail|error", re.IGNORECASE)
KERNEL_LOG_TAIL_LINES = 20
KERNEL_LOG_MAX_LINE_CHARS = 300
FAILED_KEYWORD_RE = re.compile(
    r"^[^\S\n]*\[FAIL"
    r"|^[^\S\n]*\d+ test\(s\) FAILED:"
    r"|^[^\S\n]*FAILED\b"
    r"|->[ \t]*FAIL[ \t]*$"
    r"|^[^\S\n]*=== FAILED\b"
    r"|\bAssertionError\b"
    r"|Traceback \(most recent call last\):",
    re.MULTILINE,
)


def derive_test_name(case_command):
    """Build a single-token JUnit testcase name from the shell command."""
    return re.sub(r"\s+", "_", case_command.strip())


def truncate_line(line, limit=ERROR_LOG_MAX_LINE_CHARS):
    if len(line) <= limit:
        return line
    return f"{line[:limit]} ...[truncated {len(line) - limit} chars]"


def collect_kernel_error_lines():
    try:
        result = subprocess.run(
            ["dmesg", "-T"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0 or not result.stdout:
        return None
    matched = [
        truncate_line(line, KERNEL_LOG_MAX_LINE_CHARS)
        for line in result.stdout.splitlines()
        if KERNEL_KEYWORD_RE.search(line)
    ]
    return matched[-KERNEL_LOG_TAIL_LINES:] or None


def error_log_tail(output, case_command, reason, extra_lines=(), kernel_lines=None):
    tail = [truncate_line(line) for line in (output or "").strip("\n").splitlines()]
    tail = tail[-ERROR_LOG_TAIL_LINES:]
    tail.extend(truncate_line(line) for line in extra_lines)
    case_line_count = len(tail)
    if kernel_lines:
        tail.append("")
        tail.append(f"===== kernel log lines matching fail|error (last {len(kernel_lines)}) =====")
        tail.extend(kernel_lines)
    if not tail:
        tail = ["(no output)"]
    header = f"===== last {case_line_count} lines of `{case_command}` ({reason}) ====="
    return "\n".join([header, *tail])


def apply_extra_test_args(case_command):
    """Append SP_MOE_CI_EXTRA_TEST_ARGS (e.g. --sp-only) to `test` subcommands."""
    extra = os.environ.get("SP_MOE_CI_EXTRA_TEST_ARGS", "").strip()
    if not extra:
        return case_command
    tokens = case_command.split()
    if "test" in tokens and extra not in case_command:
        return f"{case_command} {extra}"
    return case_command


def stop_case(process):
    # torchrun starts workers in separate sessions. Find them before killing
    # the launcher, while their parent links still identify this test.
    try:
        workers = psutil.Process(process.pid).children(recursive=True)
    except psutil.Error as exc:
        print(f"Could not list test descendants: {exc}", flush=True)
        workers = []
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError as exc:
        print(f"Could not stop test process group {process.pid}: {exc}", flush=True)
    for worker in workers:
        try:
            worker.kill()
        except psutil.NoSuchProcess:
            pass
        except psutil.Error as exc:
            print(f"Could not stop test process {worker.pid}: {exc}", flush=True)

    # A worker stuck in the driver can still hold a copy of the output pipe.
    # Bound both the final read and the wait for the launcher to exit.
    try:
        output, _ = process.communicate(timeout=5)
        return output
    except subprocess.TimeoutExpired as exc:
        print("Timed out draining test output after termination", flush=True)
        return exc.output
    finally:
        process.stdout.close()


def run_one_case(index, case_command, total_count, timeout_seconds=DEFAULT_TIMEOUT_SECONDS):
    effective_command = apply_extra_test_args(case_command)
    test_name = derive_test_name(case_command)
    junit_case = TestCase(name=test_name, classname="spMoeTest")

    print(f"\n[{index}/{total_count}] Running: {test_name}", flush=True)
    print(f"Command: {effective_command}", flush=True)
    print("-" * 50, flush=True)

    start_time = time.monotonic()
    stdout_output = []
    process = None
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    try:
        process = subprocess.Popen(
            effective_command,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        assert process.stdout is not None
        deadline = start_time + timeout_seconds
        stdout_fd = process.stdout.fileno()
        os.set_blocking(stdout_fd, False)
        selector = selectors.DefaultSelector()
        selector.register(stdout_fd, selectors.EVENT_READ)
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(effective_command, timeout_seconds)
                events = selector.select(timeout=min(remaining, 1.0))
                if events:
                    try:
                        chunk = os.read(stdout_fd, 4096)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        tail_text = decoder.decode(b"", final=True)
                        if tail_text:
                            print(tail_text, end="", flush=True)
                            stdout_output.append(tail_text)
                        break
                    text = decoder.decode(chunk)
                    if text:
                        print(text, end="", flush=True)
                        stdout_output.append(text)
                elif process.poll() is not None:
                    # Process exited; drain any buffered output before exiting.
                    while True:
                        try:
                            chunk = os.read(stdout_fd, 4096)
                        except BlockingIOError:
                            break
                        if not chunk:
                            break
                        text = decoder.decode(chunk)
                        if text:
                            print(text, end="", flush=True)
                            stdout_output.append(text)
                    tail_text = decoder.decode(b"", final=True)
                    if tail_text:
                        print(tail_text, end="", flush=True)
                        stdout_output.append(tail_text)
                    break
        finally:
            selector.close()

        remaining = max(1.0, deadline - time.monotonic())
        returncode = process.wait(timeout=remaining)
        duration = time.monotonic() - start_time
        junit_case.elapsed_sec = duration

        full_output = "".join(stdout_output)
        failed_keyword_found = bool(FAILED_KEYWORD_RE.search(full_output))

        if returncode == 0 and not failed_keyword_found:
            print(f"Passed: {test_name} ({duration:.1f}s)", flush=True)
            return junit_case, "passed"

        reason = (
            f"exit code {returncode}"
            if returncode != 0
            else "failure keyword detected in output"
        )
        print(f"Failed: {test_name} ({reason}, {duration:.1f}s)", flush=True)
        junit_case.add_failure_info(
            message=f"Test failed ({reason})",
            output=error_log_tail(
                full_output,
                effective_command,
                reason,
                kernel_lines=collect_kernel_error_lines(),
            ),
        )
        junit_case.stderr = error_log_tail(
            full_output,
            effective_command,
            reason,
            kernel_lines=collect_kernel_error_lines(),
        )
        return junit_case, "failed"

    except subprocess.TimeoutExpired:
        if process is not None:
            output = stop_case(process)
            tail_text = decoder.decode(output or b"", final=True)
            if tail_text:
                print(tail_text, end="", flush=True)
                stdout_output.append(tail_text)
        duration = time.monotonic() - start_time
        junit_case.elapsed_sec = duration
        reason = f"timeout after {timeout_seconds}s"
        print(f"Timeout: {test_name} ({reason})", flush=True)
        junit_case.add_failure_info(
            message="Timeout",
            output="".join(stdout_output) or "Test timed out",
        )
        junit_case.stderr = error_log_tail(
            "".join(stdout_output),
            effective_command,
            reason,
            kernel_lines=collect_kernel_error_lines(),
        )
        return junit_case, "stop"

    except Exception as exc:
        if process is not None and process.poll() is None:
            stop_case(process)
        duration = time.monotonic() - start_time
        junit_case.elapsed_sec = duration
        print(f"Exception: {test_name}, error: {exc}", flush=True)
        junit_case.add_error_info(message="Exception occurred", output=str(exc))
        junit_case.stderr = error_log_tail(
            "".join(stdout_output),
            effective_command,
            "exception",
            extra_lines=(str(exc),),
            kernel_lines=collect_kernel_error_lines(),
        )
        return junit_case, "stop"


def parse_commands(filepath):
    commands = []
    with open(filepath, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            commands.append(line)
    return commands


def resolve_build_dir(build_dir):
    if build_dir:
        return os.path.abspath(build_dir)
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))


def run_cases(caselist_path, build_dir, output_xml=OUTPUT_XML, timeout_seconds=DEFAULT_TIMEOUT_SECONDS):
    if not os.path.exists(caselist_path):
        print(f"Error: test list file not found: {caselist_path}", file=sys.stderr)
        sys.exit(1)

    test_commands = parse_commands(caselist_path)
    if not test_commands:
        print("No valid test commands found in list", file=sys.stderr)
        sys.exit(1)

    os.chdir(build_dir)
    print(f"Working directory changed to: {os.getcwd()}", flush=True)

    all_cases = []
    passed_count = 0
    total_count = len(test_commands)

    for index, cmd in enumerate(test_commands, 1):
        case_obj, outcome = run_one_case(index, cmd, total_count, timeout_seconds=timeout_seconds)
        all_cases.append(case_obj)
        if outcome == "passed":
            passed_count += 1
        elif outcome == "stop":
            # A detached worker may still own a PPU even after its launcher exits.
            reason = "Previous command timed out or the test runner failed"
            for pending in test_commands[index:]:
                skipped = TestCase(name=derive_test_name(pending), classname="spMoeTest")
                skipped.add_skipped_info(message=reason)
                all_cases.append(skipped)
            print(f"Stopping suite: {reason}. Skipped {total_count - index} commands.", flush=True)
            break

    output_xml_path = os.path.abspath(output_xml)
    os.makedirs(os.path.dirname(output_xml_path), exist_ok=True)
    suite = TestSuite("SP-MoE PR Tests", all_cases)
    with open(output_xml_path, "w", encoding="utf-8") as handle:
        TestSuite.to_file(handle, [suite], prettyprint=True)

    print(f"\nTests completed. Total: {total_count}, Passed: {passed_count}", flush=True)
    print(f"Report generated: {output_xml_path}", flush=True)
    if passed_count < total_count:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Run SP-MoE functional tests from a caselist.")
    parser.add_argument("--caselist", required=True, help="Path to the casecmd.list file")
    parser.add_argument(
        "--build-dir",
        help="Working directory containing scripts/ and tests/. Defaults to the repository root.",
    )
    parser.add_argument(
        "--output-xml",
        default=OUTPUT_XML,
        help=f"JUnit XML output path (default: {OUTPUT_XML}).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Per-case timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS}).",
    )
    args = parser.parse_args()
    run_cases(
        os.path.abspath(args.caselist),
        resolve_build_dir(args.build_dir),
        output_xml=args.output_xml,
        timeout_seconds=args.timeout,
    )


if __name__ == "__main__":
    main()
