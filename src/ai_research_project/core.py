"""Core functionality for the AI research project."""

from typing import Any, Union


def greet(name: str) -> str:
    """
    Generate a greeting message.

    Args:
        name: The name to greet.

    Returns:
        A greeting message string.

    Examples:
        >>> greet("World")
        'Hello, World!'
        >>> greet("Alice")
        'Hello, Alice!'
    """
    return f"Hello, {name}!"


def add_numbers(a: Union[int, float], b: Union[int, float]) -> Union[int, float]:
    """
    Add two numbers together.

    Args:
        a: The first number.
        b: The second number.

    Returns:
        The sum of a and b.

    Examples:
        >>> add_numbers(2, 3)
        5
        >>> add_numbers(2.5, 3.5)
        6.0
    """
    return a + b


class ResearchExperiment:
    """
    A base class for research experiments.

    This class provides a template for running AI research experiments
    with proper setup, execution, and cleanup phases.

    Attributes:
        name: The name of the experiment.
        config: Configuration dictionary for the experiment.
    """

    def __init__(self, name: str, config: dict[str, Any] | None = None) -> None:
        """
        Initialize the research experiment.

        Args:
            name: The name of the experiment.
            config: Optional configuration dictionary.
        """
        self.name = name
        self.config = config or {}
        self._is_setup = False

    def setup(self) -> None:
        """Set up the experiment environment."""
        print(f"Setting up experiment: {self.name}")
        self._is_setup = True

    def run(self) -> dict[str, Any]:
        """
        Run the experiment.

        Returns:
            A dictionary containing experiment results.

        Raises:
            RuntimeError: If the experiment hasn't been set up.
        """
        if not self._is_setup:
            raise RuntimeError(
                "Experiment must be set up before running. Call setup() first."
            )

        print(f"Running experiment: {self.name}")
        # Placeholder for actual experiment logic
        return {"status": "completed", "name": self.name}

    def cleanup(self) -> None:
        """Clean up experiment resources."""
        print(f"Cleaning up experiment: {self.name}")
        self._is_setup = False

    def __enter__(self) -> "ResearchExperiment":
        """Context manager entry."""
        self.setup()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Context manager exit."""
        self.cleanup()
