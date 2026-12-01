from pathlib import Path
import subprocess
import sys


def test_multireference_entrypoint_can_explain_inputs_without_loading_cuda():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "scripts/infer_multireference.py"), "--help"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--reference-latents" in result.stdout
    assert "--camera" in result.stdout
