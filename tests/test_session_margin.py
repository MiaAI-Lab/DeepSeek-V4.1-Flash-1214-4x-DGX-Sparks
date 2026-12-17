"""Regression tests for the Vision session memory margin."""

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASH = os.environ.get("BASH_EXE") or shutil.which("bash")


class SessionMarginTests(unittest.TestCase):

    def resolve_margin(self, env_overrides=None, local_config=None):
        self.assertIsNotNone(BASH, "Bash executable not found")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts = root / "scripts"
            scripts.mkdir()

            for name in ("common.sh", "config.sh"):
                shutil.copyfile(
                    ROOT / "scripts" / name,
                    scripts / name,
                )

            if local_config is not None:
                (scripts / "local.sh").write_text(
                    local_config,
                    encoding="utf-8",
                )

            env = os.environ.copy()
            env.pop("VISION", None)
            env.pop("SESSION_MARGIN_GIB", None)
            env.update(env_overrides or {})

            result = subprocess.run(
                [
                    BASH,
                    "-c",
                    """
                    set -euo pipefail
                    source scripts/common.sh

                    detect_listen_addrs() {
                        printf '%s\\n' '127.0.0.1'
                    }

                    resolve_fleet_file() {
                        printf '%s\\n' "$FLEET_FILE"
                    }

                    load_config
                    build_service_env
                    printf '%s\\n' "$DSGB10_ENGINE_ARGS"
                    """,
                ],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )

            margins = re.findall(
                r"(?:^|\s)--session-margin-gib\s+(\S+)",
                result.stdout,
            )

            self.assertEqual(len(margins), 1)
            return float(margins[0])

    def test_vision_default_margin(self):
        self.assertEqual(self.resolve_margin(), 12)

    def test_text_only_default_margin(self):
        self.assertEqual(
            self.resolve_margin({"VISION": "0"}),
            4,
        )

    def test_explicit_margin_override(self):
        self.assertEqual(
            self.resolve_margin({"SESSION_MARGIN_GIB": "8"}),
            8,
        )

    def test_local_config_margin_override(self):
        self.assertEqual(
            self.resolve_margin(
                local_config="SESSION_MARGIN_GIB=10\n"
            ),
            10,
        )

    def test_environment_takes_precedence_over_local_config(self):
        self.assertEqual(
            self.resolve_margin(
                env_overrides={"SESSION_MARGIN_GIB": "12"},
                local_config="SESSION_MARGIN_GIB=8\n",
            ),
            12,
        )


if __name__ == "__main__":
    unittest.main()