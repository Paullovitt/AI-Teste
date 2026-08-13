import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import benchmark_llm


class BenchmarkLlmConfigurationTests(unittest.TestCase):
    """Valida a configuração local sem carregar o modelo durante testes unitários."""

    def test_env_int_accepts_valid_integer(self):
        with mock.patch.dict(os.environ, {"TEST_INTEGER": "12"}):
            self.assertEqual(12, benchmark_llm._env_int("TEST_INTEGER", 3))

    def test_env_int_rejects_invalid_or_out_of_range_values(self):
        with mock.patch.dict(os.environ, {"TEST_INTEGER": "abc"}):
            with self.assertRaises(ValueError):
                benchmark_llm._env_int("TEST_INTEGER", 3)

        with mock.patch.dict(os.environ, {"TEST_INTEGER": "0"}):
            with self.assertRaises(ValueError):
                benchmark_llm._env_int("TEST_INTEGER", 3, minimum=1)

    def test_find_llama_honors_explicit_override(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            executable = Path(temp_dir) / "llama-cli.exe"
            executable.touch()
            with mock.patch.dict(os.environ, {"LLAMA_CLI": str(executable)}):
                self.assertEqual(str(executable.resolve()), benchmark_llm.find_llama())

    def test_extract_generated_answer_ignores_values_echoed_by_long_prompt(self):
        marker = "<<<INICIO_RESPOSTA_9F3A>>>"
        raw = (
            "Loading model...\n> HISTÓRICO: código ZX-1234 ... (truncated)\n"
            f"{marker}\nZX-9876, 210 horas, FluxPro-C03.\n"
            "[ Prompt: 100.0 t/s | Generation: 20.0 t/s ]"
        )

        answer = benchmark_llm.extract_generated_answer(raw, marker)

        self.assertNotIn("ZX-1234", answer)
        self.assertEqual("ZX-9876, 210 horas, FluxPro-C03.", answer)

    def test_extract_generated_answer_returns_empty_without_marker(self):
        self.assertEqual("", benchmark_llm.extract_generated_answer("ZX-1234", "MARCADOR"))

    def test_extract_generated_answer_handles_llama_cli_truncated_prompt(self):
        raw = (
            "> HISTÓRICO: ZX-1234 e muitos outros fatos ... (truncated)\n"
            "ZX-9876 | 210 | FluxPro-C03 | E300 | 42\n"
            "[ Prompt: 100.0 t/s | Generation: 20.0 t/s ]"
        )

        answer = benchmark_llm.extract_generated_answer(raw, "MARCADOR_OMITIDO")

        self.assertEqual("ZX-9876 | 210 | FluxPro-C03 | E300 | 42", answer)

    def test_run_builds_command_with_configured_gpu_layers_and_threads(self):
        completed = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="Resposta de teste",
            stderr="eval time = 100.00 ms / 10 tokens (100.00 tokens per second)",
        )

        with tempfile.NamedTemporaryFile(suffix=".gguf") as model_file:
            with (
                mock.patch.object(benchmark_llm, "MODEL", Path(model_file.name)),
                mock.patch.object(benchmark_llm, "LLAMA", "llama-cli.exe"),
                mock.patch.object(benchmark_llm, "GPU_LAYERS", 24),
                mock.patch.object(benchmark_llm, "CPU_THREADS", 6),
                mock.patch.object(benchmark_llm, "gpu_sample", return_value=None),
                mock.patch.object(benchmark_llm.subprocess, "run", return_value=completed) as run_mock,
            ):
                result = benchmark_llm.run("Olá", n_predict=8, ctx=512, temperature=0.0)

        command = run_mock.call_args.args[0]
        self.assertEqual("24", command[command.index("-ngl") + 1])
        self.assertEqual("6", command[command.index("-t") + 1])
        self.assertEqual("0.0", command[command.index("--temp") + 1])
        self.assertEqual(0, result["returncode"])
        self.assertEqual(100.0, result["generation_tps"])


if __name__ == "__main__":
    unittest.main()
