# Presence of this file makes pytest treat orbiter_server/ as the rootdir
# and adds it to sys.path so tests can `import geom`, `import models`, etc.
import pytest

from config import settings


@pytest.fixture(autouse=True)
def _a_storage_of_its_own(tmp_path_factory: pytest.TempPathFactory,
                          monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test persists into a throwaway folder. A `ModelState` saves
    itself on every update, to `settings.storage_dir`: without this, a test
    that updates the model writes over the state file of the server installed
    in this checkout — its calibration included. Nor does a test send its scans
    to the ScanLab this checkout's `.env` names."""
    monkeypatch.setattr(settings, "storage_dir", tmp_path_factory.mktemp("storage"))
    monkeypatch.setattr(settings, "scanlab_url", "")
