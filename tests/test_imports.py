import os
import subprocess
import sys

from slotguard.experiment import child_env

LEFT = ["config", "clock", "clockstate", "policy", "dispatcher", "backend_sim", "analysis", "plots",
        "calibrate", "experiment", "cli", "report"]
RIGHT = ["backend_torch", "ran", "tenants", "probe", "xproc", "greenctx"]


# Makes torch unimportable. (Setting sys.modules["torch"] = None also does that, but scipy then
# finds the None entry and fails on it, so a finder is used instead.)
NO_TORCH = (
    "import sys\n"
    "class _NoTorch:\n"
    "    def find_spec(self, name, path=None, target=None):\n"
    "        if name == 'torch' or name.startswith('torch.'):\n"
    "            raise ImportError('torch hidden for this test')\n"
    "sys.meta_path.insert(0, _NoTorch())\n")


def _py(code, tmp_path):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          cwd=str(tmp_path), timeout=300, env=child_env())


def test_left_column_without_torch(tmp_path):
    code = (
        NO_TORCH + "import importlib\n"
        f"for m in {LEFT!r}: importlib.import_module('slotguard.' + m)\n"
        "from slotguard.cli import main\n"
        f"rc = main(['sim', '--out', {str(tmp_path / 'runs')!r}])\n"
        "assert rc == 0, rc\n"
        "assert 'torch' not in sys.modules\n"
        "print('OK')\n")
    p = _py(code, tmp_path)
    assert p.returncode == 0, p.stderr[-2000:]
    assert "OK" in p.stdout


def test_analysis_and_report_import_neither_torch_nor_matplotlib(tmp_path):
    code = ("import sys, importlib\n"
            "for m in ('analysis', 'report'): importlib.import_module('slotguard.' + m)\n"
            "bad = [m for m in ('torch', 'matplotlib') if m in sys.modules]\n"
            "assert not bad, bad\n"
            "print('OK')\n")
    p = _py(code, tmp_path)
    assert p.returncode == 0 and "OK" in p.stdout, p.stderr[-2000:]


def test_gpu_commands_without_torch_exit_3(tmp_path):
    code = (NO_TORCH + "from slotguard.cli import main\n"
            "print('RC', main(['run', '--tenant', 'matmul']), main(['probe']))\n")
    p = _py(code, tmp_path)
    assert "RC 3 3" in p.stdout, p.stdout + p.stderr


def test_right_column_does_not_initialise_cuda(tmp_path):
    code = ("import importlib, torch\n"
            f"for m in {RIGHT!r}: importlib.import_module('slotguard.' + m)\n"
            "assert not torch.cuda.is_initialized()\n"
            "print('OK')\n")
    p = _py(code, tmp_path)
    assert p.returncode == 0, p.stderr[-2000:]
    assert os.path.isdir(str(tmp_path))
