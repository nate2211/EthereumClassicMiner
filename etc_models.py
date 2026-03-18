from __future__ import annotations

import time
from dataclasses import dataclass, field, fields
from typing import Any, Mapping, Optional


def _coerce_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return bool(default)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return bool(default)


def _coerce_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return int(default)
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return int(default)
            if text.lower().startswith("0x"):
                return int(text, 16)
            return int(float(text))
        return int(value)
    except Exception:
        return int(default)


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return float(default)
        return float(value)
    except Exception:
        return float(default)


@dataclass
class EtcMinerConfig:
    host: str = "etc.2miners.com"
    port: int = 1010
    login: str = "0xYOUR_ETC_WALLET.worker"
    password: str = "x"
    agent: str = "OpenCL-ETC/1.0"
    use_tls: bool = False

    socket_timeout_s: float = 30.0
    rpc_timeout_s: float = 15.0
    submit_timeout_s: float = 15.0
    work_poll_interval_s: float = 1.0
    hashrate_report_interval_s: float = 30.0
    idle_sleep_s: float = 0.02

    scan_backend: str = "auto"
    allow_backend_fallbacks: bool = True
    strict_real_hashing: bool = True
    dry_run_submissions: bool = False

    native_dll_path: str = "EthereumClassicProject.dll"

    opencl_loader: str = "OpenCL.dll"
    kernel_path: str = "etc_hashimoto_scan.cl"
    build_options: str = "-cl-std=CL1.2"
    platform_index: int = 0
    device_index: int = 0
    local_work_size: Optional[int] = 128
    opencl_require_full_dag: bool = True
    opencl_verify_candidates: bool = True

    opencl_scan_window_nonces: int = 262_144
    native_scan_window_nonces: int = 65_536
    python_scan_window_nonces: int = 2_048
    max_results_per_scan: int = 16

    native_light_chunk_nonces: int = 1_024
    native_full_chunk_nonces: int = 65_536
    python_chunk_nonces: int = 1_024

    algorithm: str = "etchash"
    etchash_activation_block: int = 11_700_000

    # legacy compatibility so older GUI/config JSON still loads
    enable_experimental_opencl: bool = False
    scan_window_nonces: int = 0
    opencl_upload_timeout_s: float = 120.0

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "EtcMinerConfig":
        if not isinstance(raw, Mapping):
            return cls()

        data = dict(raw)
        legacy_scan_window = _coerce_int(data.get("scan_window_nonces"), 0)

        kwargs: dict[str, Any] = {}
        valid_names = {f.name for f in fields(cls)}

        for name in valid_names:
            if name in data:
                kwargs[name] = data[name]

        if legacy_scan_window > 0:
            if "opencl_scan_window_nonces" not in kwargs:
                kwargs["opencl_scan_window_nonces"] = legacy_scan_window
            if "native_scan_window_nonces" not in kwargs:
                kwargs["native_scan_window_nonces"] = min(legacy_scan_window, 65_536)
            if "python_scan_window_nonces" not in kwargs:
                kwargs["python_scan_window_nonces"] = min(legacy_scan_window, 4_096)

        cfg = cls(**kwargs)

        cfg.host = str(cfg.host or "").strip() or "etc.2miners.com"
        cfg.port = _coerce_int(cfg.port, 1010)
        cfg.login = str(cfg.login or "").strip()
        cfg.password = str(cfg.password or "x").strip() or "x"
        cfg.agent = str(cfg.agent or "OpenCL-ETC/1.0").strip() or "OpenCL-ETC/1.0"
        cfg.use_tls = _coerce_bool(cfg.use_tls, False)

        cfg.socket_timeout_s = max(0.1, _coerce_float(cfg.socket_timeout_s, 30.0))
        cfg.rpc_timeout_s = max(0.1, _coerce_float(cfg.rpc_timeout_s, 15.0))
        cfg.submit_timeout_s = max(0.1, _coerce_float(cfg.submit_timeout_s, 15.0))
        cfg.work_poll_interval_s = max(0.05, _coerce_float(cfg.work_poll_interval_s, 1.0))
        cfg.hashrate_report_interval_s = max(1.0, _coerce_float(cfg.hashrate_report_interval_s, 30.0))
        cfg.idle_sleep_s = max(0.001, _coerce_float(cfg.idle_sleep_s, 0.02))

        cfg.allow_backend_fallbacks = _coerce_bool(cfg.allow_backend_fallbacks, True)
        cfg.strict_real_hashing = _coerce_bool(cfg.strict_real_hashing, True)
        cfg.dry_run_submissions = _coerce_bool(cfg.dry_run_submissions, False)

        cfg.native_dll_path = str(cfg.native_dll_path or "EthereumClassicProject.dll").strip() or "EthereumClassicProject.dll"
        cfg.opencl_loader = str(cfg.opencl_loader or "OpenCL.dll").strip() or "OpenCL.dll"
        cfg.kernel_path = str(cfg.kernel_path or "etc_hashimoto_scan.cl").strip() or "etc_hashimoto_scan.cl"
        cfg.build_options = str(cfg.build_options or "-cl-std=CL1.2").strip() or "-cl-std=CL1.2"

        cfg.platform_index = max(0, _coerce_int(cfg.platform_index, 0))
        cfg.device_index = max(0, _coerce_int(cfg.device_index, 0))
        if cfg.local_work_size is not None:
            cfg.local_work_size = max(1, _coerce_int(cfg.local_work_size, 128))

        cfg.opencl_require_full_dag = _coerce_bool(cfg.opencl_require_full_dag, True)
        cfg.opencl_verify_candidates = _coerce_bool(cfg.opencl_verify_candidates, True)

        cfg.opencl_scan_window_nonces = max(1, _coerce_int(cfg.opencl_scan_window_nonces, 262_144))
        cfg.native_scan_window_nonces = max(1, _coerce_int(cfg.native_scan_window_nonces, 65_536))
        cfg.python_scan_window_nonces = max(1, _coerce_int(cfg.python_scan_window_nonces, 2_048))
        cfg.max_results_per_scan = max(1, _coerce_int(cfg.max_results_per_scan, 16))

        cfg.native_light_chunk_nonces = max(1, _coerce_int(cfg.native_light_chunk_nonces, 1_024))
        cfg.native_full_chunk_nonces = max(1, _coerce_int(cfg.native_full_chunk_nonces, 65_536))
        cfg.python_chunk_nonces = max(1, _coerce_int(cfg.python_chunk_nonces, 1_024))

        cfg.algorithm = cfg.normalized_algorithm()
        cfg.etchash_activation_block = max(0, _coerce_int(cfg.etchash_activation_block, 11_700_000))

        cfg.enable_experimental_opencl = _coerce_bool(cfg.enable_experimental_opencl, False)
        cfg.scan_window_nonces = max(0, _coerce_int(cfg.scan_window_nonces, 0))
        cfg.opencl_upload_timeout_s = max(1.0, _coerce_float(cfg.opencl_upload_timeout_s, 120.0))

        return cfg

    def normalized_scan_backend(self) -> str:
        text = (self.scan_backend or "auto").strip().lower()
        if text in {"opencl", "native", "python", "auto"}:
            return text
        return "auto"

    def normalized_algorithm(self) -> str:
        text = (self.algorithm or "etchash").strip().lower()
        if text in {"etchash", "ethash"}:
            return text
        return "etchash"

    def backend_priority(self) -> list[str]:
        backend = self.normalized_scan_backend()
        if backend == "opencl":
            return ["opencl", "native", "python"] if self.allow_backend_fallbacks else ["opencl"]
        if backend == "native":
            return ["native", "python"] if self.allow_backend_fallbacks else ["native"]
        if backend == "python":
            return ["python"]
        return ["opencl", "native", "python"]

    def scan_window_for_backend(self, backend_name: str) -> int:
        name = (backend_name or "").strip().lower()
        if name == "opencl":
            return max(1, int(self.opencl_scan_window_nonces))
        if name == "native":
            return max(1, int(self.native_scan_window_nonces))
        if name == "python":
            return max(1, int(self.python_scan_window_nonces))
        return max(1, int(self.native_scan_window_nonces))


@dataclass
class EtcSession:
    authorized: bool = False
    connected: bool = False


@dataclass
class EtcWorkPackage:
    job_id: str
    pow_hash_hex: str
    seed_hash_hex: str
    target_hex: str
    target_int: int = 0
    epoch: int = 0
    block_height: int = 0
    algorithm: str = "etchash"
    received_at: float = field(default_factory=time.time)


@dataclass
class EtcPreparedWork:
    job_id: str
    pow_hash_hex: str
    seed_hash_hex: str
    target_hex: str
    pow_hash32: bytes
    seed_hash32: bytes
    target32_be: bytes
    target_int: int
    epoch: int
    block_height: int = 0
    algorithm: str = "etchash"


@dataclass
class EtcCandidateShare:
    job_id: str
    nonce_hex: str
    mix_digest_hex: str
    result_hash_hex: str = ""
    backend: str = ""


@dataclass
class SubmitResult:
    accepted: bool
    status: str = ""
    error: str = ""
    raw: Any = None