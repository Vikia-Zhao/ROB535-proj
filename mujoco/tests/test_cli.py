"""Diagnostics must work on machines without optional GPU support."""

import subprocess
import sys

from pred_safety_autdrive.cli import main


def test_doctor_without_nvidia_tools_or_gpu_extras(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["autodrive", "doctor"])
    monkeypatch.setitem(sys.modules, "torch", None)

    def missing_command(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "run", missing_command)
    main()

    output = capsys.readouterr().out
    assert "mujoco" in output
    assert "nvidia-smi not found" in output
    assert "GPU extras are not installed" in output


def test_doctor_reports_driver_failure(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["autodrive", "doctor"])
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], returncode=1, stdout="", stderr="Failed to initialize NVML"
        ),
    )
    main()

    output = capsys.readouterr().out
    assert "nvidia-smi failed (exit 1): Failed to initialize NVML" in output
    assert "GPU extras are not installed" in output
