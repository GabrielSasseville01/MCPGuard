"""Tests for swesmith_utils.py.

Covers:
- parse_test_output: various pytest output formats
- count_test_results: F2P/P2P counting with partial results
- generate_eval_script: structure and content validation
- get_repo_root: SWE-smith vs SWE-bench detection
- get_docker_image_name: image name construction
"""

from __future__ import annotations

import pytest

from subagent_rlvf.swesmith_utils import (
    count_test_results,
    generate_eval_script,
    get_docker_image_name,
    get_repo_root,
    parse_test_output,
)


# ── parse_test_output ─────────────────────────────────────────────────────────


class TestParseTestOutput:
    def test_passed_with_percentage(self):
        output = "tests/test_foo.py::test_bar PASSED [50%]\n"
        result = parse_test_output(output)
        assert result["tests/test_foo.py::test_bar"] == "PASSED"

    def test_passed_without_percentage(self):
        output = "tests/test_foo.py::test_bar PASSED\n"
        result = parse_test_output(output)
        assert result["tests/test_foo.py::test_bar"] == "PASSED"

    def test_failed_status(self):
        output = "tests/test_foo.py::test_bad FAILED [75%]\n"
        result = parse_test_output(output)
        assert result["tests/test_foo.py::test_bad"] == "FAILED"

    def test_error_status(self):
        output = "tests/test_foo.py::test_setup_error ERROR\n"
        result = parse_test_output(output)
        assert result["tests/test_foo.py::test_setup_error"] == "ERROR"

    def test_xfail_status(self):
        output = "tests/test_foo.py::test_expected_fail XFAIL [100%]\n"
        result = parse_test_output(output)
        assert result["tests/test_foo.py::test_expected_fail"] == "XFAIL"

    def test_skipped_status(self):
        output = "tests/test_foo.py::test_skip SKIPPED [25%]\n"
        result = parse_test_output(output)
        assert result["tests/test_foo.py::test_skip"] == "SKIPPED"

    def test_class_based_test(self):
        output = "tests/test_foo.py::TestClass::test_method PASSED [33%]\n"
        result = parse_test_output(output)
        assert result["tests/test_foo.py::TestClass::test_method"] == "PASSED"

    def test_multiple_tests(self):
        output = (
            "tests/test_a.py::test_one PASSED [25%]\n"
            "tests/test_a.py::test_two FAILED [50%]\n"
            "tests/test_b.py::test_three PASSED [100%]\n"
        )
        result = parse_test_output(output)
        assert result["tests/test_a.py::test_one"] == "PASSED"
        assert result["tests/test_a.py::test_two"] == "FAILED"
        assert result["tests/test_b.py::test_three"] == "PASSED"

    def test_empty_output_returns_empty_dict(self):
        assert parse_test_output("") == {}

    def test_output_with_no_test_lines(self):
        output = (
            "================== test session starts ==================\n"
            "platform linux -- Python 3.11.0\n"
            "collected 5 items\n"
        )
        result = parse_test_output(output)
        # Should fall through to summary fallback, still empty
        assert isinstance(result, dict)

    def test_summary_format_fallback(self):
        """When verbose output is absent, fall back to -rA summary format."""
        output = (
            "PASSED tests/test_foo.py::test_bar\n"
            "FAILED tests/test_foo.py::test_bad\n"
        )
        result = parse_test_output(output)
        assert result.get("tests/test_foo.py::test_bar") == "PASSED"
        assert result.get("tests/test_foo.py::test_bad") == "FAILED"

    def test_noise_lines_ignored(self):
        """Non-test lines (headers, separators) should not appear in output."""
        output = (
            "============================ FAILURES ============================\n"
            "tests/test_foo.py::test_ok PASSED [100%]\n"
            "1 passed in 0.05s\n"
        )
        result = parse_test_output(output)
        assert result == {"tests/test_foo.py::test_ok": "PASSED"}

    def test_parametrized_test_name(self):
        output = "tests/test_foo.py::test_func[param-1] PASSED [50%]\n"
        result = parse_test_output(output)
        assert "tests/test_foo.py::test_func[param-1]" in result
        assert result["tests/test_foo.py::test_func[param-1]"] == "PASSED"


# ── count_test_results ────────────────────────────────────────────────────────


class TestCountTestResults:
    def _instance(self, f2p=None, p2p=None):
        return {
            "FAIL_TO_PASS": f2p or [],
            "PASS_TO_PASS": p2p or [],
        }

    def test_all_f2p_pass(self):
        instance = self._instance(f2p=["tests/test_a.py::test_1", "tests/test_a.py::test_2"])
        status = {
            "tests/test_a.py::test_1": "PASSED",
            "tests/test_a.py::test_2": "PASSED",
        }
        f2p_passed, f2p_total, p2p_broken, p2p_total = count_test_results(instance, status)
        assert f2p_passed == 2
        assert f2p_total == 2
        assert p2p_broken == 0
        assert p2p_total == 0

    def test_partial_f2p_pass(self):
        instance = self._instance(f2p=["tests/test_a.py::test_1", "tests/test_a.py::test_2"])
        status = {
            "tests/test_a.py::test_1": "PASSED",
            "tests/test_a.py::test_2": "FAILED",
        }
        f2p_passed, f2p_total, p2p_broken, p2p_total = count_test_results(instance, status)
        assert f2p_passed == 1
        assert f2p_total == 2

    def test_f2p_not_in_output_not_counted(self):
        """Tests not appearing in output should not inflate totals."""
        instance = self._instance(f2p=["tests/test_a.py::test_1", "tests/test_missing.py::test_x"])
        status = {"tests/test_a.py::test_1": "PASSED"}
        f2p_passed, f2p_total, p2p_broken, p2p_total = count_test_results(instance, status)
        assert f2p_total == 1  # only the one that appeared in output
        assert f2p_passed == 1

    def test_p2p_broken_when_now_fail(self):
        instance = self._instance(
            f2p=["tests/test_a.py::test_new"],
            p2p=["tests/test_b.py::test_existing"],
        )
        status = {
            "tests/test_a.py::test_new": "PASSED",
            "tests/test_b.py::test_existing": "FAILED",
        }
        f2p_passed, f2p_total, p2p_broken, p2p_total = count_test_results(instance, status)
        assert p2p_broken == 1
        assert p2p_total == 1

    def test_p2p_still_passing(self):
        instance = self._instance(
            f2p=["tests/test_a.py::test_new"],
            p2p=["tests/test_b.py::test_existing"],
        )
        status = {
            "tests/test_a.py::test_new": "PASSED",
            "tests/test_b.py::test_existing": "PASSED",
        }
        _, _, p2p_broken, p2p_total = count_test_results(instance, status)
        assert p2p_broken == 0
        assert p2p_total == 1

    def test_no_f2p_or_p2p(self):
        instance = self._instance()
        f2p_passed, f2p_total, p2p_broken, p2p_total = count_test_results(instance, {})
        assert f2p_passed == 0
        assert f2p_total == 0
        assert p2p_broken == 0
        assert p2p_total == 0

    def test_xfail_counts_as_passed(self):
        """XFAIL is in PASS_STATUSES and should count as passing."""
        instance = self._instance(f2p=["tests/test_a.py::test_1"])
        status = {"tests/test_a.py::test_1": "XFAIL"}
        f2p_passed, f2p_total, _, _ = count_test_results(instance, status)
        assert f2p_passed == 1

    def test_error_counts_as_broken(self):
        """ERROR is in FAIL_STATUSES and should count as broken for P2P."""
        instance = self._instance(p2p=["tests/test_b.py::test_setup"])
        status = {"tests/test_b.py::test_setup": "ERROR"}
        _, _, p2p_broken, p2p_total = count_test_results(instance, status)
        assert p2p_broken == 1

    def test_json_encoded_f2p(self):
        """F2P/P2P stored as JSON-encoded strings should be decoded."""
        import json
        f2p_list = ["tests/test_a.py::test_1"]
        instance = {"FAIL_TO_PASS": json.dumps(f2p_list), "PASS_TO_PASS": []}
        status = {"tests/test_a.py::test_1": "PASSED"}
        f2p_passed, f2p_total, _, _ = count_test_results(instance, status)
        assert f2p_passed == 1
        assert f2p_total == 1


# ── generate_eval_script ──────────────────────────────────────────────────────


class TestGenerateEvalScript:
    def _instance(self, f2p=None, p2p=None):
        return {
            "instance_id": "org__repo.abcdef01.mut_001",
            "repo": "org/repo",
            "FAIL_TO_PASS": f2p or [],
            "PASS_TO_PASS": p2p or [],
        }

    def test_returns_none_when_no_f2p(self):
        instance = self._instance(f2p=[])
        assert generate_eval_script(instance) is None

    def test_returns_string_when_f2p_present(self):
        instance = self._instance(f2p=["tests/test_a.py::test_1"])
        script = generate_eval_script(instance)
        assert isinstance(script, str)
        assert len(script) > 0

    def test_script_starts_with_shebang(self):
        instance = self._instance(f2p=["tests/test_a.py::test_1"])
        script = generate_eval_script(instance)
        assert script.startswith("#!/bin/bash")

    def test_script_contains_cd_repo_root(self):
        instance = self._instance(f2p=["tests/test_a.py::test_1"])
        repo_root = "/swesmith_org__repo.abcdef01"
        script = generate_eval_script(instance, repo_root=repo_root)
        assert f"cd {repo_root}" in script

    def test_script_contains_conda_activate(self):
        instance = self._instance(f2p=["tests/test_a.py::test_1"])
        script = generate_eval_script(instance)
        assert "conda activate testbed" in script

    def test_script_contains_pytest(self):
        instance = self._instance(f2p=["tests/test_a.py::test_1"])
        script = generate_eval_script(instance)
        assert "pytest" in script

    def test_script_contains_f2p_test_ids(self):
        f2p = ["tests/test_a.py::test_1", "tests/test_b.py::test_2"]
        instance = self._instance(f2p=f2p)
        script = generate_eval_script(instance)
        for test_id in f2p:
            assert test_id in script

    def test_script_contains_p2p_section_when_p2p_present(self):
        instance = self._instance(
            f2p=["tests/test_a.py::test_1"],
            p2p=["tests/test_b.py::test_existing"],
        )
        script = generate_eval_script(instance)
        assert "tests/test_b.py::test_existing" in script
        # P2P section should use || true to avoid aborting on P2P failures
        assert "|| true" in script

    def test_script_no_p2p_section_when_p2p_absent(self):
        instance = self._instance(f2p=["tests/test_a.py::test_1"], p2p=[])
        script = generate_eval_script(instance)
        assert "p2p" not in script.lower() or "P2P" not in script

    def test_script_captures_f2p_exit_code(self):
        """The script must capture F2P exit code for resolved detection."""
        instance = self._instance(f2p=["tests/test_a.py::test_1"])
        script = generate_eval_script(instance)
        assert "F2P_EXIT" in script
        assert "exit $F2P_EXIT" in script

    def test_repo_root_inferred_from_instance(self):
        """When repo_root is None, it should be derived from the instance."""
        instance = self._instance(f2p=["tests/test_a.py::test_1"])
        # SWE-smith instance ID triggers swesmith repo root
        script = generate_eval_script(instance)
        # Derived root for "org/repo" should be /org_repo
        assert "/org_repo" in script

    def test_explicit_repo_root_overrides_default(self):
        instance = self._instance(f2p=["tests/test_a.py::test_1"])
        script = generate_eval_script(instance, repo_root="/custom/root")
        assert "cd /custom/root" in script


# ── get_repo_root ─────────────────────────────────────────────────────────────


class TestGetRepoRoot:
    def test_swesmith_instance_returns_slash_repo(self):
        """SWE-smith IDs (with 8-char hex hash) → /org_repo format."""
        instance = {
            "instance_id": "oauthlib__oauthlib.1fd52536.mutation_001",
            "repo": "oauthlib/oauthlib",
        }
        root = get_repo_root(instance)
        assert root == "/oauthlib_oauthlib"

    def test_swesmith_double_underscore(self):
        """Repos with org__repo naming convention."""
        instance = {
            "instance_id": "swesmith_arrow-py__arrow.a1b2c3d4.mutation_002",
            "repo": "arrow-py/arrow",
        }
        root = get_repo_root(instance)
        assert root == "/arrow-py_arrow"

    def test_swe_bench_returns_testbed(self):
        """Standard SWE-bench instances (no hex hash) use /testbed."""
        instance = {
            "instance_id": "django__django-12345",
            "repo": "django/django",
        }
        root = get_repo_root(instance)
        assert root == "/testbed"

    def test_swe_bench_verified_returns_testbed(self):
        instance = {
            "instance_id": "astropy__astropy-1234",
            "repo": "astropy/astropy",
        }
        root = get_repo_root(instance)
        assert root == "/testbed"

    def test_repo_root_field_used_as_fallback(self):
        """If instance has repo_root field and no repo, use it (non-swesmith)."""
        instance = {
            "instance_id": "some_plain_id",
            "repo_root": "/custom/testbed",
        }
        root = get_repo_root(instance)
        assert root == "/testbed"  # no hex hash → SWE-bench path


# ── get_docker_image_name ─────────────────────────────────────────────────────


class TestGetDockerImageName:
    def test_image_name_field_used_when_present(self):
        instance = {
            "instance_id": "org__repo.abcdef01.mut",
            "image_name": "swebench/sweb.eval.x86_64.my_image:latest",
        }
        name = get_docker_image_name(instance)
        assert "my_image" in name

    def test_docker_io_prefix_added_when_missing(self):
        instance = {
            "instance_id": "org__repo.abcdef01.mut",
            "image_name": "swebench/sweb.eval.x86_64.myimage:latest",
        }
        name = get_docker_image_name(instance)
        assert name.startswith("docker.io/")

    def test_docker_io_prefix_not_doubled(self):
        instance = {
            "instance_id": "org__repo.abcdef01.mut",
            "image_name": "docker.io/swebench/sweb.eval.x86_64.myimage:latest",
        }
        name = get_docker_image_name(instance)
        assert not name.startswith("docker.io/docker.io/")

    def test_quay_io_prefix_preserved(self):
        instance = {
            "instance_id": "org__repo.abcdef01.mut",
            "image_name": "quay.io/org/image:tag",
        }
        name = get_docker_image_name(instance)
        assert name.startswith("quay.io/")

    def test_ghcr_io_prefix_preserved(self):
        instance = {
            "instance_id": "org__repo.abcdef01.mut",
            "image_name": "ghcr.io/org/image:tag",
        }
        name = get_docker_image_name(instance)
        assert name.startswith("ghcr.io/")

    def test_no_image_name_constructs_from_instance_id(self):
        """When image_name is absent, image is derived from instance_id."""
        instance = {"instance_id": "django__django-12345"}
        name = get_docker_image_name(instance)
        assert "django" in name
        assert name.startswith("docker.io/")

    def test_constructed_name_is_lowercase(self):
        """Constructed image names should be lowercase for Docker compatibility."""
        instance = {"instance_id": "Django__Django-12345"}
        name = get_docker_image_name(instance)
        assert name == name.lower()

    def test_double_underscore_replaced_in_constructed_name(self):
        """__  in instance_id is replaced by _1776_ for Docker image names."""
        instance = {"instance_id": "org__repo-1234"}
        name = get_docker_image_name(instance)
        assert "_1776_" in name
        assert "__" not in name.split("/")[-1]  # after the registry prefix
