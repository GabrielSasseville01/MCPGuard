"""Tests for core functionality."""

import pytest

from ai_research_project.core import ResearchExperiment, add_numbers, greet


class TestGreet:
    """Tests for the greet function."""

    @pytest.mark.unit
    def test_greet_basic(self) -> None:
        """Test basic greeting functionality."""
        result = greet("World")
        assert result == "Hello, World!"

    @pytest.mark.unit
    def test_greet_custom_name(self) -> None:
        """Test greeting with custom name."""
        result = greet("Alice")
        assert result == "Hello, Alice!"

    @pytest.mark.unit
    def test_greet_empty_string(self) -> None:
        """Test greeting with empty string."""
        result = greet("")
        assert result == "Hello, !"


class TestAddNumbers:
    """Tests for the add_numbers function."""

    @pytest.mark.unit
    def test_add_integers(self) -> None:
        """Test adding two integers."""
        result = add_numbers(2, 3)
        assert result == 5

    @pytest.mark.unit
    def test_add_floats(self) -> None:
        """Test adding two floats."""
        result = add_numbers(2.5, 3.5)
        assert result == 6.0

    @pytest.mark.unit
    def test_add_mixed_types(self) -> None:
        """Test adding integer and float."""
        result = add_numbers(2, 3.5)
        assert result == 5.5

    @pytest.mark.unit
    def test_add_negative_numbers(self) -> None:
        """Test adding negative numbers."""
        result = add_numbers(-5, 3)
        assert result == -2

    @pytest.mark.unit
    def test_add_zero(self) -> None:
        """Test adding zero."""
        result = add_numbers(5, 0)
        assert result == 5


class TestResearchExperiment:
    """Tests for the ResearchExperiment class."""

    @pytest.mark.unit
    def test_experiment_initialization(self) -> None:
        """Test experiment initialization."""
        exp = ResearchExperiment("test_exp")
        assert exp.name == "test_exp"
        assert exp.config == {}
        assert not exp._is_setup

    @pytest.mark.unit
    def test_experiment_initialization_with_config(self) -> None:
        """Test experiment initialization with config."""
        config = {"learning_rate": 0.001, "batch_size": 32}
        exp = ResearchExperiment("test_exp", config)
        assert exp.name == "test_exp"
        assert exp.config == config

    @pytest.mark.unit
    def test_experiment_setup(self) -> None:
        """Test experiment setup."""
        exp = ResearchExperiment("test_exp")
        exp.setup()
        assert exp._is_setup

    @pytest.mark.unit
    def test_experiment_run_without_setup(self) -> None:
        """Test that running without setup raises error."""
        exp = ResearchExperiment("test_exp")
        with pytest.raises(
            RuntimeError, match="Experiment must be set up before running"
        ):
            exp.run()

    @pytest.mark.unit
    def test_experiment_run_with_setup(self) -> None:
        """Test experiment run after setup."""
        exp = ResearchExperiment("test_exp")
        exp.setup()
        result = exp.run()
        assert result["status"] == "completed"
        assert result["name"] == "test_exp"

    @pytest.mark.unit
    def test_experiment_cleanup(self) -> None:
        """Test experiment cleanup."""
        exp = ResearchExperiment("test_exp")
        exp.setup()
        assert exp._is_setup
        exp.cleanup()
        assert not exp._is_setup

    @pytest.mark.unit
    def test_experiment_context_manager(self) -> None:
        """Test experiment as context manager."""
        exp = ResearchExperiment("test_exp")
        assert not exp._is_setup

        with exp as e:
            assert e._is_setup
            result = e.run()
            assert result["status"] == "completed"

        assert not exp._is_setup


@pytest.mark.integration
class TestIntegration:
    """Integration tests."""

    def test_full_workflow(self) -> None:
        """Test a complete workflow."""
        # Create and run an experiment
        with ResearchExperiment("integration_test", {"param": 1}) as exp:
            result = exp.run()
            assert result["status"] == "completed"

        # Use utility functions
        greeting = greet("Integration Test")
        assert "Integration Test" in greeting

        total = add_numbers(10, 20)
        assert total == 30
