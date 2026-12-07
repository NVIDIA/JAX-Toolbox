"""Exercise the actual AF3 shell launchers using fake GPU/model tools."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="af3-launcher-test-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.input_dir = self.directory / "inputs with spaces"
        self.input_dir.mkdir()
        self.input_json = self.input_dir / "bench_L02048.json"
        self.input_json.write_text('{"name": "preserve-me"}')
        self.model_dir = self.directory / "model with spaces"
        self.model_dir.mkdir()
        self.log = self.directory / "commands.jsonl"
        self.env = {**os.environ, "PYTHON": sys.executable, "INPUT_DIR": str(self.input_dir),
                    "INPUT_JSON": str(self.input_json), "MODEL_DIR": str(self.model_dir),
                    "BENCH": str(FIXTURES / "fake_tools.py"), "AF3_TEST_LOG": str(self.log),
                    "OUT_DIR": str(self.directory / "new outputs"), "GPU": "0",
                    "WARM_RUNS": "15", "PROFILE_RUNS": "1", "XLA_FLAGS": "", "XLA_FLAGS_EXTRA": "",
                    "PYTHONPATH": str(FIXTURES), "PYTHONDONTWRITEBYTECODE": "1"}
        self.env.pop("AF3_TEST_FAIL", None)
        nsys = self.directory / "fake_nsys"
        shutil.copyfile(FIXTURES / "fake_tools.py", nsys)
        nsys.chmod(0o700)
        self.env["NSYS"] = str(nsys)

    def run_script(self, relative, *, expected=0):
        result = subprocess.run(["bash", str(ROOT / relative)], env=self.env,
                                cwd=self.directory, text=True, capture_output=True)
        if expected == 0:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def test_shell_syntax_and_symlinks(self):
        for script in ROOT.rglob("*.sh"):
            result = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        links = [p for p in ROOT.rglob("*") if p.is_symlink()]
        self.assertEqual(len(links), 5)
        for link in links:
            self.assertTrue(link.is_file(), f"Broken symlink: {link}")
            self.assertIn(".github/container/alphafold_files", str(link.resolve()))

    def test_benchmark_both_arms_and_comparator(self):
        self.env["XLA_FLAGS"] = '--xla_dump_to="/a directory/dump" --xla_gpu_enable_pdl=true'
        self.env["XLA_FLAGS_EXTRA"] = "--xla_gpu_enable_pdl_launch true"
        self.run_script("2_run_benchmark/run.sh")
        calls = self.calls()
        self.assertEqual(len(calls), 2)
        for call, enabled in zip(calls, ("false", "true")):
            tokens = shlex.split(call["flags"])
            self.assertIn(f"--xla_gpu_enable_pdl={enabled}", tokens)
            self.assertIn(f"--xla_gpu_enable_pdl_launch={enabled}", tokens)
            self.assertEqual(sum(t.startswith("--xla_gpu_enable_pdl=") for t in tokens), 1)
            self.assertIn("--xla_gpu_enable_latency_hiding_scheduler=true", tokens)
            self.assertIn("--xla_dump_to=/a directory/dump", tokens)
            self.assertIn('--xla_dump_to="/a directory/dump"', call["flags"])
            self.assertIn(str(self.input_json), call["args"])
            self.assertEqual(call["gpu"], "0")
            self.assertEqual(call["args"][call["args"].index("--warm-runs") + 1], "15")
        result = subprocess.run([sys.executable, str(ROOT / "2_run_benchmark/compare_results.py"),
                                 "--dir", self.env["OUT_DIR"]], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("+10.00%", result.stdout)  # synthetic fixture, not a measured GPU result

    def test_benchmark_refuses_overwrite(self):
        self.run_script("2_run_benchmark/run.sh")
        result = self.run_script("2_run_benchmark/run.sh", expected=1)
        self.assertIn("Refusing to overwrite", result.stderr)
        self.assertEqual(len(self.calls()), 2)

    def test_disabled_command_buffers_rejected(self):
        self.env["XLA_FLAGS"] = "--xla_gpu_enable_command_buffer=''"
        result = self.run_script("2_run_benchmark/run.sh", expected=1)
        self.assertIn("CUDA graphs must remain ON", result.stderr)
        self.assertFalse(self.log.exists())

    def test_missing_input_fails_before_launch(self):
        self.env["INPUT_JSON"] = str(self.directory / "missing.json")
        self.run_script("2_run_benchmark/run.sh", expected=1)
        self.assertFalse(self.log.exists())

    def test_failed_off_arm_stops_pair(self):
        self.env["AF3_TEST_FAIL"] = "inference"
        self.run_script("2_run_benchmark/run.sh", expected=1)
        self.assertEqual(len(self.calls()), 1)

    def test_nsys_creates_outputs_and_forwards_flags(self):
        self.run_script("3_nsys_profile/run.sh")
        nsight = [c for c in self.calls() if c["kind"] == "nsys"]
        self.assertEqual(len(nsight), 2)
        for call in nsight:
            self.assertIn("--cuda-graph-trace=node", call["args"])
            self.assertNotIn("--force-overwrite=true", call["args"])
        for arm in ("off", "on"):
            self.assertTrue((Path(self.env["OUT_DIR"]) / f"af3_cg_on_pdl_{arm}.nsys-rep").is_file())
        self.run_script("3_nsys_profile/run.sh", expected=1)
        self.assertEqual(len(self.calls()), 4)

    def test_nsys_default_output_directory(self):
        # Relocate only the shell files to avoid writing test outputs in the repo.
        relocated = self.directory / "relocated_af3"
        (relocated / "3_nsys_profile").mkdir(parents=True)
        shutil.copyfile(ROOT / "common.sh", relocated / "common.sh")
        script = relocated / "3_nsys_profile/run.sh"
        shutil.copyfile(ROOT / "3_nsys_profile/run.sh", script)
        self.env.pop("OUT_DIR")
        result = subprocess.run(["bash", str(script)], env=self.env, cwd=self.directory,
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((relocated / "outputs/nsys/af3_cg_on_pdl_on.nsys-rep").is_file())

    def test_xprof_paths_and_iteration_count(self):
        self.run_script("4_xprof_profile/run.sh")
        for call in self.calls():
            self.assertEqual(call["args"][call["args"].index("--profile-runs") + 1], "1")
        for arm in ("off", "on"):
            self.assertTrue((Path(self.env["OUT_DIR"]) / f"profiles/trace_cg_on_pdl_{arm}/mock.xplane.pb").is_file())
        self.run_script("4_xprof_profile/run.sh", expected=1)
        self.assertEqual(len(self.calls()), 2)

    def test_preparation_preserves_inputs_and_generates_missing_lengths(self):
        self.env["GENERATE_PARAMETERS"] = str(FIXTURES / "fake_tools.py")
        self.run_script("1_generate_files/prepare_input_files.sh")
        self.assertEqual(self.input_json.read_text(), '{"name": "preserve-me"}')
        created = json.loads((self.input_dir / "bench_L00512.json").read_text())
        self.assertEqual(len(created["sequences"][0]["protein"]["sequence"]), 512)
        self.assertTrue((self.model_dir / "random_weights.bin.zst").is_file())
        self.assertEqual(len(list(self.input_dir.glob("*.json"))), 6)

    def test_preparation_refuses_existing_parameters(self):
        self.env["GENERATE_PARAMETERS"] = str(FIXTURES / "fake_tools.py")
        weights = self.model_dir / "existing.bin"
        weights.write_text("keep me")
        result = self.run_script("1_generate_files/prepare_input_files.sh", expected=1)
        self.assertIn("not an empty directory", result.stderr)
        self.assertEqual(weights.read_text(), "keep me")
        self.assertFalse(self.log.exists())

    def test_preparation_with_all_inputs_already_present(self):
        self.env["GENERATE_PARAMETERS"] = str(FIXTURES / "fake_tools.py")
        for length in (512, 1024, 2048, 3072, 4096, 5120):
            (self.input_dir / f"bench_L{length:05d}.json").write_text("preserve existing input")
        self.run_script("1_generate_files/prepare_input_files.sh")
        self.assertTrue(all(p.read_text() == "preserve existing input" for p in self.input_dir.glob("*.json")))


if __name__ == "__main__":
    unittest.main()
