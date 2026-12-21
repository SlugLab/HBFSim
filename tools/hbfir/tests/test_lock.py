"""An explicitly requested GPU lock cannot be silently bypassed."""
import pytest
from hbfir.cuda_runner import gpu_lock


def test_missing_lock_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        with gpu_lock(str(tmp_path / "missing" / "lock")):
            pass
