"""Tests for _find_cached_repo in swesmith_generator.py.

Tests that the two naming conventions (simple org_repo and SWE-smith
swesmith_org__repo.hash) are both resolved correctly when the cache dir
is populated with matching directories.
"""

from __future__ import annotations

from pathlib import Path

import pytest


# Import the private helper (acceptable in tests targeting internal logic)
from subagent_rlvf.swesmith_generator import _find_cached_repo


# ── No cache dir ─────────────────────────────────────────────────────────────

class TestNoCacheDir:
    def test_none_repo_cache_dir_returns_none(self, tmp_path):
        result = _find_cached_repo("django/django", repo_cache_dir=None)
        assert result is None

    def test_empty_string_cache_dir_returns_none(self, tmp_path):
        result = _find_cached_repo("django/django", repo_cache_dir="")
        assert result is None


# ── Convention 1: simple org_repo ────────────────────────────────────────────

class TestSimpleNaming:
    def test_finds_simple_cached_repo(self, tmp_path):
        """Convention 1: cache_root/org_repo (single underscore)."""
        repo_dir = tmp_path / "django_django"
        repo_dir.mkdir()
        result = _find_cached_repo("django/django", repo_cache_dir=str(tmp_path))
        assert result == repo_dir

    def test_not_present_returns_none(self, tmp_path):
        result = _find_cached_repo("django/django", repo_cache_dir=str(tmp_path))
        assert result is None

    def test_wrong_repo_not_found(self, tmp_path):
        (tmp_path / "flask_flask").mkdir()
        result = _find_cached_repo("django/django", repo_cache_dir=str(tmp_path))
        assert result is None

    def test_org_with_hyphen(self, tmp_path):
        """org/repo with hyphens maps to org_repo directory."""
        repo_dir = tmp_path / "arrow-py_arrow"
        repo_dir.mkdir()
        result = _find_cached_repo("arrow-py/arrow", repo_cache_dir=str(tmp_path))
        assert result == repo_dir


# ── Convention 2: swesmith_org__repo.hash ────────────────────────────────────

class TestSWESmithNaming:
    def test_finds_swesmith_cached_repo(self, tmp_path):
        """Convention 2: cache_root/swesmith_org__repo.hexhash (glob match)."""
        repo_dir = tmp_path / "swesmith_oauthlib__oauthlib.1fd52536"
        repo_dir.mkdir()
        result = _find_cached_repo("oauthlib/oauthlib", repo_cache_dir=str(tmp_path))
        assert result == repo_dir

    def test_finds_swesmith_repo_any_hash(self, tmp_path):
        """Any hash suffix is accepted — we glob for it."""
        repo_dir = tmp_path / "swesmith_django__django.deadbeef"
        repo_dir.mkdir()
        result = _find_cached_repo("django/django", repo_cache_dir=str(tmp_path))
        assert result == repo_dir

    def test_multiple_hashes_returns_first_sorted(self, tmp_path):
        """When multiple hash variants exist, returns the first (sorted by name)."""
        dir_a = tmp_path / "swesmith_myorg__myrepo.aaaaaaaa"
        dir_b = tmp_path / "swesmith_myorg__myrepo.zzzzzzzz"
        dir_a.mkdir()
        dir_b.mkdir()
        result = _find_cached_repo("myorg/myrepo", repo_cache_dir=str(tmp_path))
        assert result == dir_a

    def test_swesmith_not_present_returns_none(self, tmp_path):
        result = _find_cached_repo("oauthlib/oauthlib", repo_cache_dir=str(tmp_path))
        assert result is None


# ── Priority: simple convention takes precedence over swesmith ────────────────

class TestNamingPriority:
    def test_simple_preferred_over_swesmith(self, tmp_path):
        """If both naming conventions exist, the simple one is returned first."""
        simple = tmp_path / "django_django"
        swesmith = tmp_path / "swesmith_django__django.cafebabe"
        simple.mkdir()
        swesmith.mkdir()
        result = _find_cached_repo("django/django", repo_cache_dir=str(tmp_path))
        assert result == simple
