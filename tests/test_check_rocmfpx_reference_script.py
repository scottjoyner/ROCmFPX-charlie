"""Hermetic contract checks for scripts/check-rocmfpx-reference.sh.

The real probe compiles and runs the C reference test. These cases replace the
compiler with a fake that records its arguments and emits a stub test binary,
so failure propagation and ROOT/BUILD_DIR handling are checked without a C
toolchain or any writes to the source tree.

Runs standalone with ``python3 tests/test_check_rocmfpx_reference_script.py``
or through pytest.
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "check-rocmfpx-reference.sh"

# Logs every compiler argument, then either fails or writes a stub test
# executable that records each launch and exits with FAKE_TEST_EXIT.
FAKE_CC = r"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$@" > "$FAKE_CC_LOG"
if [ "${FAKE_CC_FAIL:-0}" = "1" ]; then
    echo "fake compiler failure" >&2
    exit 1
fi
out=""
prev=""
for arg in "$@"; do
    if [ "$prev" = "-o" ]; then out="$arg"; fi
    prev="$arg"
done
[ -n "$out" ]
printf '#!/usr/bin/env bash\nprintf ran >> "$FAKE_TEST_MARKER"\nexit %s\n' "${FAKE_TEST_EXIT:-0}" > "$out"
chmod +x "$out"
"""


class CheckRocmFpxReferenceScript(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.build_dir = self.root / "build"
        self.log = self.root / "cc-args.log"
        self.marker = self.root / "ran.log"
        self.fake_cc = self.root / "fake-cc"
        self.fake_cc.write_text(FAKE_CC, encoding="utf-8")
        self.fake_cc.chmod(0o755)

    def env_for_fake_cc(self):
        env = os.environ.copy()
        env.update(
            CC=str(self.fake_cc),
            ROOT=str(self.root),
            BUILD_DIR=str(self.build_dir),
            FAKE_CC_LOG=str(self.log),
            FAKE_TEST_MARKER=str(self.marker),
            FAKE_CC_FAIL="0",
            FAKE_TEST_EXIT="0",
        )
        return env

    def run_probe(self, script=None, *, env=None, stale_binary=False):
        if stale_binary:
            self.build_dir.mkdir(parents=True, exist_ok=True)
            stale = self.build_dir / "test-rocmfpx"
            stale.write_text(
                '#!/usr/bin/env bash\nprintf stale >> "$FAKE_TEST_MARKER"\n',
                encoding="utf-8",
            )
            stale.chmod(0o755)
        result = subprocess.run(
            ["bash", str(script or SCRIPT)],
            env=env or self.env_for_fake_cc(),
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        args = self.log.read_text(encoding="utf-8").splitlines() if self.log.exists() else []
        ran = self.marker.read_text(encoding="utf-8") if self.marker.exists() else ""
        return result, args, ran

    def test_compiler_failure_does_not_launch_stale_binary(self):
        env = self.env_for_fake_cc()
        env["FAKE_CC_FAIL"] = "1"
        result, args, ran = self.run_probe(env=env, stale_binary=True)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("fake compiler failure", result.stderr)
        self.assertTrue(args, "compiler should still have been invoked")
        self.assertEqual(ran, "", "a failed compile must not run the stale test binary")

    def test_reference_test_failure_is_propagated(self):
        env = self.env_for_fake_cc()
        env["FAKE_TEST_EXIT"] = "7"
        result, _, ran = self.run_probe(env=env)

        self.assertEqual(result.returncode, 7)
        self.assertEqual(ran, "ran")

    def test_root_and_build_dir_overrides_reach_the_compiler(self):
        result, args, ran = self.run_probe()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(ran, "ran")
        self.assertTrue((self.build_dir / "test-rocmfpx").exists())
        for expected in (
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-pedantic",
            "-lm",
            f"-I{self.root}/ggml/include",
            f"-I{self.root}/ggml/rocmfpx",
            f"{self.root}/ggml/rocmfpx/rocmfpx.c",
            f"{self.root}/ggml/rocmfpx/test_rocmfpx.c",
            "-o",
            f"{self.build_dir}/test-rocmfpx",
        ):
            self.assertIn(expected, args)

    def test_default_build_dir_is_derived_from_script_root(self):
        # Copy the probe so the default ROOT resolves into the throwaway tree.
        copied = self.root / "scripts" / SCRIPT.name
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SCRIPT, copied)

        env = self.env_for_fake_cc()
        env.pop("ROOT", None)
        env.pop("BUILD_DIR", None)
        result, _, ran = self.run_probe(script=copied, env=env)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(ran, "ran")
        self.assertTrue((self.root / "build-rocmfpx-reference" / "test-rocmfpx").exists())


if __name__ == "__main__":
    unittest.main()
