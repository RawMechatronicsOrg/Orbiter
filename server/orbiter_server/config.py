from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    storage_dir: Path = Path("./data")
    # Thumbnail tiers (sizes/qualities) live in camera_adapter.THUMB_TIERS;
    # config no longer carries them.
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:5174,http://127.0.0.1:5174"
    port: int = 8000
    # Default camera_adapter preset when the client doesn't specify one.
    # Override via ORBITER_DEFAULT_CAMERA_PRESET=sm22 in .env when running
    # against a Galaxy S22 (SM-S921B) etc. See camera_adapter.py.
    default_camera_preset: str = "native"

    # ESP32 firmware host. The server is the sole proxy to the firmware
    # (Viser pattern). The firmware announces itself as orbiter.local (mDNS);
    # set ORBITER_ESP_IP in .env for a fixed address. A host found by mDNS
    # auto-discovery or set from the UI (model.esp_ip) takes precedence.
    # Live state is streamed from the firmware's ws://<esp_ip>/ws/log.
    esp_ip: str = "orbiter.local"

    # The phone's base URL (e.g. http://<phone-ip>:8080; any path is
    # ignored) — the CameraStreamer capture node or IP Webcam, see camera_io.
    # The env default only; the live value is the UI-editable model.camera_url.
    # Empty → captures fail (no stand-in image) and a scan refuses to start.
    camera_url: str = ""

    # AZ-encoder harmonic correction — calibration "stage B" (1st+2nd harmonic
    # of the AS5600 reading). The calibration carries the harmonics only when
    # the held-out photographs say they help ("auto"). With it off, calibration
    # solves no harmonic and any stored one is ignored everywhere (viz, capture
    # poses, accuracy test).
    #
    # On by default since 2026-11-22. It was off because on the earlier rig the
    # coefficients pinned to their ±bound (a ~10° correction: a magnet-mounting
    # problem, not an encoder model). The tile-map calibrations of 2026-11-19
    # solved again with it: the 1st harmonic is 0.45°, the 2nd about 0.1°,
    # the same in both runs and nowhere near a bound; the held-out camera
    # position went from 1.77 to 0.51 mm, and on the stops of 27 scans the
    # machine model's error (a scan's constant offset aside) from 1.45 to
    # 0.50 mm. Turn it off (ORBITER_AZ_HARMONIC_ENABLED=false) if a solve pins
    # a coefficient to its bound again.
    az_harmonic_enabled: bool = True

    # Scan loop timing (scan_task.py).
    #
    # scan_move_settle_s — pause between a move finishing and the first photo
    # at that point. 0.8 s is what the geometry calibration waits at every
    # pose before it shoots and reads the encoders (calibration._SETTLE_S):
    # the mount transform every capture pose is computed with was solved from
    # frames taken that long after a move, so scan photos are taken under the
    # same condition — arm at rest, and a ~10 Hz pose stream that has reported
    # the settled angles. 0 restores the old "shoot as the move returns".
    #
    # scan_light_settle_s — pause between switching a rig light or the laser
    # and the photo taken under it. The LEDs switch at once; this is for the
    # camera: about a dozen frames at 30 fps, so no frame still in the
    # sensor pipeline from before the switch is the one that gets stored. A
    # camera on auto exposure (IP Webcam) needs longer to re-meter — raise it.
    scan_move_settle_s: float = 0.8
    scan_light_settle_s: float = 0.4

    # ScanLab, the store of scans on the local network (scanlab_upload.py):
    # its base URL and upload token. With a URL set, every machine scan is sent
    # there while it is being recorded; empty = scans stay on this server.
    #
    # scanlab_scan_mbit caps the rate, in Mbit/s, while the rig scans or
    # calibrates; 0 = no cap. The rig, the phone and this server may share one
    # Wi-Fi, where an uncapped copy has knocked the rig off mid-sweep. A server
    # on a cable can have it higher. What the cap leaves behind goes at full
    # speed once the scan has ended.
    scanlab_url: str = ""
    scanlab_token: str = ""
    scanlab_scan_mbit: float = 20.0

    # Host API (routes/host.py, docs/HOST_API.md): phone sessions uploaded
    # into {storage_dir}/sessions/. These routes take files from the network,
    # so every body is capped and a bearer token can be demanded.
    # Empty token = no authentication (a LAN the owner trusts); set
    # ORBITER_HOST_TOKEN and every /host route wants `Authorization: Bearer`.
    host_token: str = ""
    host_max_photo_bytes: int = 32 * 1024 * 1024    # one JPEG
    host_max_cloud_bytes: int = 512 * 1024 * 1024   # laser.ply / scan.ply
    host_max_sweep_bytes: int = 512 * 1024 * 1024   # one video chunk of sweep/ (docs/SWEEP.md)
    # The rest of sweep/ (sidecars, rig logs, run.json) is parsed in memory to
    # be checked: a 5 s sidecar is ~20 KB, a rig log segment ~100 KB.
    host_max_sweep_json_bytes: int = 16 * 1024 * 1024
    host_max_json_bytes: int = 1024 * 1024          # session.json, one row

    model_config = SettingsConfigDict(
        env_prefix="ORBITER_",
        env_file=".env",
        extra="ignore",
    )

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def scans_dir(self) -> Path:
        return self.storage_dir / "scans"

    @property
    def captures_dir(self) -> Path:
        return self.storage_dir / "captures"

    @property
    def sessions_dir(self) -> Path:
        """Phone sessions taken in by the host API (session_store.py)."""
        return self.storage_dir / "sessions"


settings = Settings()
