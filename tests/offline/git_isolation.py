"""Keep fixture Git repositories away from the repository that runs the tests."""
import os
import subprocess
from unittest.mock import patch


def fixture_env():
    """Detach from the caller's repository without discarding its Git configuration policy."""
    # Read-only metadata query: ignore host global/system config so an invalid file cannot break it.
    query_env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    query_env.update({"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"})
    names = subprocess.check_output(["git", "rev-parse", "--local-env-vars"], text=True,
                                    env=query_env).split()
    # Git calls these local too, but dropping them can undo caller overrides
    # for signing and hooks. GIT_CONFIG itself can name a repo file; drop it.
    local = set(names) - {"GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS"}
    return {key: value for key, value in os.environ.items() if key not in local}


def isolate_git_env(case):
    """Apply the same policy to direct fixture runs and restore it after the test."""
    env = patch.dict(os.environ, fixture_env(), clear=True)
    env.start()
    case.addCleanup(env.stop)
