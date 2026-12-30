"""Offline tests for scripts/common.sh run_smoke_test: the API key is sent, and never on a command line. No server, no GPU."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

COMMON = Path(__file__).resolve().parents[1] / "scripts" / "common.sh"
RUN = ('source "$COMMON"; primary_lan_addr() { echo 127.0.0.1; }; log() { :; }; '
       'PORT=1 MODEL_NAME=m API_KEY_FILE="$KEY_FILE"; run_smoke_test')
KEY = "sk-test-0123456789abcdef"

# Stands in for curl: notes its arguments and the headers it would send (`-H @file` is read, as curl reads it).
STUB = r"""#!/usr/bin/env bash
dir=${0%/*}
printf '%s\n' "$*" >> "$dir/argv"
url= sent=
while (($#)); do
  case $1 in
    -H) if [[ $2 == @* ]]; then sent+=$(< "${2#@}"); else sent+=$2; fi; sent+=';'; shift ;;
    http*) url=$1 ;;
  esac
  shift
done
printf '%s %s\n' "${url#http://127.0.0.1:1}" "$sent" >> "$dir/sent"
case $url in
  */v1/models) echo '{"data":[{"id":"m"}]}' ;;
  */metrics) echo 'tensorfold:max_context_tokens 1' ;;
  *) echo pong ;;
esac
"""


def smoke_test(key):
    """Run run_smoke_test with the stub as curl; return (argument lines, {path: headers sent})."""
    with tempfile.TemporaryDirectory() as tmp:
        curl = Path(tmp, "curl")
        curl.write_text(STUB)
        curl.chmod(0o755)
        key_file = "none"
        if key:
            key_file = str(Path(tmp, "key"))
            Path(key_file).write_text(key + "\n")
        env = dict(os.environ, PATH=f"{tmp}:{os.environ['PATH']}", COMMON=str(COMMON), KEY_FILE=key_file)
        run = subprocess.run(["bash", "-euo", "pipefail", "-c", RUN], env=env, capture_output=True, text=True)
        assert run.returncode == 0, run.stderr
        sent = dict(line.split(" ", 1) for line in Path(tmp, "sent").read_text().splitlines())
        return Path(tmp, "argv").read_text(), sent


class TestSmokeTestKey(unittest.TestCase):
    def test_key_is_not_on_a_command_line(self):
        argv, _ = smoke_test(KEY)
        self.assertNotIn(KEY, argv)

    def test_every_authenticated_call_sends_the_key(self):
        _, sent = smoke_test(KEY)
        for path in ("/v1/models", "/v1/chat/completions"):
            self.assertIn(f"Authorization: Bearer {KEY};", sent[path])
        self.assertIn(f"x-api-key: {KEY};", sent["/v1/messages"])

    def test_without_a_key_file_no_key_header_is_sent(self):
        _, sent = smoke_test(None)
        for headers in sent.values():
            self.assertNotIn("Authorization", headers)
            self.assertNotIn("x-api-key", headers)


if __name__ == "__main__":
    unittest.main()
