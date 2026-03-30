"""Pytest configuration: stub heavy training-stack imports for unit tests.

swesmith_generator.py imports ray, sweagent, skyrl_train, loguru, and omegaconf
at the module level.  These are GPU/cluster packages not available on a plain
CPU test node.  We inject lightweight stubs into sys.modules *before* any test
module is collected so that test_find_cached_repo (and any other test that
imports swesmith_generator) can load without the full training stack.

Tests that exercise ray/sweagent behaviour directly should be marked
``@pytest.mark.integration`` and skipped in this environment.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock


def _stub(name: str, **attrs) -> types.ModuleType:
    """Return a module stub registered under *name* (and all parent packages)."""
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    # Ensure every parent package exists in sys.modules
    parts = name.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        if parent not in sys.modules:
            sys.modules[parent] = types.ModuleType(parent)
    return mod


# ── ray ───────────────────────────────────────────────────────────────────────
# ray.remote is used as a decorator; return a no-op that passes the class/fn through.
_ray = _stub("ray", remote=lambda *a, **kw: (lambda f: f) if not a else a[0])

# ── loguru ────────────────────────────────────────────────────────────────────
_stub("loguru", logger=MagicMock())

# ── omegaconf ─────────────────────────────────────────────────────────────────
_stub("omegaconf", DictConfig=dict)

# ── yaml ─────────────────────────────────────────────────────────────────────
# pyyaml is lightweight but may not be installed; stub it to be safe.
if "yaml" not in sys.modules:
    _stub("yaml", safe_load=MagicMock(), dump=MagicMock())

# ── sweagent ─────────────────────────────────────────────────────────────────
_SWEEnv = type("SWEEnv", (), {"_reset_repository": MagicMock()})
_stub("sweagent")
_stub("sweagent.environment")
_stub("sweagent.environment.swe_env", SWEEnv=_SWEEnv)
_stub("sweagent.environment.repo",
      GithubRepoConfig=MagicMock(), LocalRepoConfig=MagicMock())
_stub("sweagent.agent")
_stub("sweagent.agent.problem_statement", TextProblemStatement=MagicMock())
_stub("sweagent.run")
_stub("sweagent.run.run_single", RunSingle=MagicMock(), RunSingleConfig=MagicMock())

# ── skyrl_train ───────────────────────────────────────────────────────────────
_BatchMetadata = type("BatchMetadata", (), {"global_step": 0})
_TrajectoryID = str

_SkyRLGymGenerator = type("SkyRLGymGenerator", (), {
    "__init__": lambda self, *a, **kw: None,
    "generate": MagicMock(),
})
_GeneratorInput = type("GeneratorInput", (), {})
_GeneratorOutput = type("GeneratorOutput", (), {})

_stub("skyrl_train")
_stub("skyrl_train.generators")
_stub("skyrl_train.generators.base",
      BatchMetadata=_BatchMetadata, TrajectoryID=_TrajectoryID)
_stub("skyrl_train.generators.skyrl_gym_generator",
      SkyRLGymGenerator=_SkyRLGymGenerator,
      GeneratorInput=_GeneratorInput,
      GeneratorOutput=_GeneratorOutput)
_stub("skyrl_train.generators.utils",
      encode_messages_subset=MagicMock(),
      get_rollout_metrics=MagicMock(),
      get_trajectory_data_from_results=MagicMock())
_stub("skyrl_train.inference_engines")
_stub("skyrl_train.inference_engines.inference_engine_client",
      InferenceEngineClient=MagicMock())
_stub("skyrl_train.inference_engines.utils",
      get_sampling_params_for_backend=MagicMock())
