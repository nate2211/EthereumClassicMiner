from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable, Optional

from etc_models import EtcCandidateShare, EtcMinerConfig, EtcPreparedWork, EtcWorkPackage
from etc_native import EthereumClassicNativeBridge
from etc_opencl_scanner import OpenCLEtchashScanner
from etc_pool_connection import EthereumClassicPoolConnection
from etc_reference_scanner import NativeEtcScanner, PythonEtcScanner
from etc_utils import prepare_work, work_identity_from_pkg


class RollingHashrate:
    def __init__(self, window_seconds: float = 30.0) -> None:
        self.window_seconds = float(window_seconds)
        self._samples: deque[tuple[float, float]] = deque()
        self._total_hashes = 0.0

    def add_hashes(self, count: float, now: Optional[float] = None) -> None:
        if count <= 0:
            return
        ts = time.time() if now is None else float(now)
        self._samples.append((ts, float(count)))
        self._total_hashes += float(count)
        self._prune(ts)

    def rate(self, now: Optional[float] = None) -> float:
        ts = time.time() if now is None else float(now)
        self._prune(ts)
        if self.window_seconds <= 0:
            return 0.0
        return self._total_hashes / self.window_seconds

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._samples and self._samples[0][0] < cutoff:
            _, value = self._samples.popleft()
            self._total_hashes -= float(value)
        if self._total_hashes < 0.0:
            self._total_hashes = 0.0


class EthereumClassicMinerWorker:
    def __init__(
        self,
        config: EtcMinerConfig,
        on_log: Optional[Callable[[str], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = EtcMinerConfig.from_mapping(config.__dict__ if hasattr(config, "__dict__") else {})
        self.on_log = on_log or (lambda msg: print(msg, flush=True))
        self.on_status = on_status or (lambda status: print(f"[status] {status}", flush=True))

        self._stop = threading.Event()
        self._work_lock = threading.Lock()

        self._current_pkg: Optional[EtcWorkPackage] = None
        self._prepared_work: Optional[EtcPreparedWork] = None
        self._nonce_cursor: int = 0
        self._current_identity: str = ""
        self._submitted_share_keys: set[str] = set()

        self._hashrate = RollingHashrate(window_seconds=30.0)
        self._last_hashrate_log_at = 0.0

        self._disabled_backends: set[str] = set()

        self.native = EthereumClassicNativeBridge(self.config.native_dll_path, self.on_log)
        self.client = EthereumClassicPoolConnection(
            config=self.config,
            on_log=self.on_log,
            on_work=self._on_work,
            on_status=self.on_status,
        )

        self.scanner = self._make_scanner()
        self._scanner_name = str(getattr(self.scanner, "name", "unknown"))
        self._scanner_real_hashing = bool(getattr(self.scanner, "is_real_hashing", False))
    def _reset_runtime_state(self) -> None:
        with self._work_lock:
            self._current_pkg = None
            self._prepared_work = None
            self._nonce_cursor = 0
            self._current_identity = ""
            self._submitted_share_keys.clear()

        self._hashrate = RollingHashrate(window_seconds=30.0)
        self._last_hashrate_log_at = 0.0
    def _maybe_disable_backend_for_run(self, backend_name: str, exc: Exception) -> None:
        msg = str(exc)
        if backend_name == "opencl" and (
            "missing required exports" in msg
            or "OpenCL backend requires" in msg
            or "Neither OpenCL kernel was found" in msg
        ):
            self._disabled_backends.add("opencl")
            self.on_log(f"[worker] disabling {backend_name} for this run: {msg}")

    def _build_scanner(self, backend_name: str):
        if backend_name in self._disabled_backends:
            raise RuntimeError(f"backend disabled for this run: {backend_name}")

        if backend_name == "opencl":
            scanner = OpenCLEtchashScanner(self.config, self.on_log, native=self.native)
        elif backend_name == "native":
            scanner = NativeEtcScanner(self.config, self.on_log, native=self.native)
        elif backend_name == "python":
            scanner = PythonEtcScanner(self.config, self.on_log, native=self.native)
        else:
            raise RuntimeError(f"unsupported backend: {backend_name}")

        scanner.initialize()
        if self.config.strict_real_hashing and not bool(getattr(scanner, "is_real_hashing", False)):
            raise RuntimeError("backend did not activate real hashing")
        return scanner

    def _make_scanner(self):
        failures: list[str] = []

        for backend_name in self.config.backend_priority():
            try:
                scanner = self._build_scanner(backend_name)
                self.on_log(f"[worker] scanner={backend_name}")
                return scanner
            except Exception as exc:
                self._maybe_disable_backend_for_run(backend_name, exc)
                failures.append(f"{backend_name}: {exc}")
                self.on_log(f"[worker] backend {backend_name} unavailable: {exc}")

        caps = (
            f"dll_available={self.native.available} "
            f"hash_full={self.native.can_hash_full} "
            f"search_full={self.native.can_search_full} "
            f"light_cache={getattr(self.native, 'has_light_cache_support', False)} "
            f"full_dag={getattr(self.native, 'has_full_dag_exports', False)}"
        )
        raise RuntimeError("no usable real-hashing backend available; " + " | ".join(failures) + f" | {caps}")

    def _runtime_failover(self, failed_backend: str) -> bool:
        priority = self.config.backend_priority()
        try:
            idx = priority.index(failed_backend)
        except ValueError:
            idx = -1

        for backend_name in priority[idx + 1:]:
            try:
                scanner = self._build_scanner(backend_name)
                try:
                    self.scanner.close()
                except Exception:
                    pass
                self.scanner = scanner
                self._scanner_name = backend_name
                self._scanner_real_hashing = bool(getattr(scanner, "is_real_hashing", False))
                self.on_log(f"[worker] runtime fallback scanner={backend_name}")
                return True
            except Exception as exc:
                self._maybe_disable_backend_for_run(backend_name, exc)
                self.on_log(f"[worker] runtime fallback {backend_name} unavailable: {exc}")

        return False

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        reconnect_enabled = bool(getattr(self.config, "reconnect_on_disconnect", True))
        reconnect_initial_delay = max(0.5, float(getattr(self.config, "reconnect_initial_delay_s", 2.0)))
        reconnect_max_delay = max(reconnect_initial_delay, float(getattr(self.config, "reconnect_max_delay_s", 30.0)))
        reconnect_delay = reconnect_initial_delay

        self.on_status("starting")

        try:
            while not self._stop.is_set():
                if not self.client.alive:
                    self._reset_runtime_state()
                    try:
                        self.client.connect()
                        reconnect_delay = reconnect_initial_delay
                        self.on_status("running")
                    except Exception as exc:
                        self.on_log(f"[worker] connect failed: {exc}")
                        if not reconnect_enabled or self._stop.is_set():
                            break
                        self.on_status("reconnecting")
                        if self._stop.wait(reconnect_delay):
                            break
                        reconnect_delay = min(reconnect_max_delay, reconnect_delay * 1.5)
                        continue

                while not self._stop.is_set() and self.client.alive:
                    pkg, work, identity = self._get_work_snapshot()

                    if pkg is None:
                        if not self.client.alive and self.client.fatal_error:
                            break
                        time.sleep(float(self.config.idle_sleep_s))
                        continue

                    if work is None:
                        work = self._prepare_current_work(pkg)
                        identity = work_identity_from_pkg(pkg)

                    scan_count = self.config.scan_window_for_backend(self._scanner_name)
                    max_results = max(1, int(self.config.max_results_per_scan))
                    start_nonce = self._reserve_nonce_window(scan_count)

                    self.on_log(
                        f"[scan] backend={self._scanner_name} job={work.job_id} epoch={work.epoch} "
                        f"height={getattr(work, 'block_height', 0)} start_nonce={start_nonce:016x} count={scan_count}"
                    )

                    started_perf = time.perf_counter()
                    try:
                        found = self.scanner.scan(
                            work=work,
                            start_nonce=start_nonce,
                            count=scan_count,
                            max_results=max_results,
                        )
                    except Exception as exc:
                        self.client.set_hashrate(0.0)
                        self.on_log(f"[worker] scan error scanner={self._scanner_name}: {exc}")

                        if self.config.allow_backend_fallbacks and self._runtime_failover(self._scanner_name):
                            continue

                        time.sleep(max(0.1, float(self.config.idle_sleep_s)))
                        continue

                    elapsed_s = max(0.000001, time.perf_counter() - started_perf)
                    finished_wall = time.time()
                    if self._scanner_real_hashing:
                        self._hashrate.add_hashes(scan_count, now=finished_wall)
                        hashrate_hs = self._hashrate.rate(now=finished_wall)
                        self.client.set_hashrate(hashrate_hs)
                        self._maybe_log_hashrate(hashrate_hs, scan_count, elapsed_s, finished_wall)

                    _, _, latest_identity = self._get_work_snapshot()
                    if latest_identity != identity:
                        if found:
                            self.on_log(f"[worker] stale result batch dropped for job={work.job_id} count={len(found)}")
                        continue

                    if not found:
                        continue

                    for share in found:
                        if not self.client.alive:
                            break

                        _, _, latest_identity = self._get_work_snapshot()
                        if latest_identity != identity:
                            self.on_log(f"[worker] stale share dropped job={work.job_id} nonce={share.nonce_hex}")
                            break

                        if self._is_duplicate_share(identity, share):
                            self.on_log(
                                f"[submit] skipped duplicate job={share.job_id} nonce={share.nonce_hex} backend={share.backend}"
                            )
                            continue

                        result = self.client.submit(share, pow_hash_hex=work.pow_hash_hex)
                        if result.accepted:
                            self.on_log(
                                f"[submit] accepted backend={share.backend or self._scanner_name} job={share.job_id} "
                                f"nonce={share.nonce_hex} mix={share.mix_digest_hex}"
                            )
                            self._mark_share_submitted(identity, share)
                        else:
                            self.on_log(
                                f"[submit] rejected backend={share.backend or self._scanner_name} job={share.job_id} "
                                f"nonce={share.nonce_hex} error={result.error or result.status}"
                            )

                if self._stop.is_set():
                    break

                reason = self.client.fatal_error or "connection lost"
                self.client.set_hashrate(0.0)
                self.on_log(f"[worker] pool connection lost: {reason}")

                try:
                    self.client.close()
                except Exception:
                    pass

                if not reconnect_enabled:
                    break

                self.on_status("reconnecting")
                self._reset_runtime_state()

                if self._stop.wait(reconnect_delay):
                    break

                reconnect_delay = min(reconnect_max_delay, reconnect_delay * 1.5)

        finally:
            try:
                self.client.close()
            finally:
                try:
                    self.scanner.close()
                except Exception:
                    pass
                try:
                    self.native.close()
                except Exception:
                    pass

    def _on_work(self, pkg: EtcWorkPackage) -> None:
        identity = work_identity_from_pkg(pkg)
        with self._work_lock:
            self._current_pkg = pkg
            self._prepared_work = None
            self._nonce_cursor = 0
            self._current_identity = identity
            self._submitted_share_keys.clear()

        self.on_log(
            f"[worker] new_work job_id={pkg.job_id} epoch={pkg.epoch} "
            f"height={pkg.block_height} algo={pkg.algorithm} target={pkg.target_hex}"
        )

    def _get_work_snapshot(self) -> tuple[Optional[EtcWorkPackage], Optional[EtcPreparedWork], str]:
        with self._work_lock:
            return self._current_pkg, self._prepared_work, self._current_identity

    def _prepare_current_work(self, pkg: EtcWorkPackage) -> EtcPreparedWork:
        prepared = prepare_work(pkg)
        identity = work_identity_from_pkg(pkg)
        with self._work_lock:
            if self._current_identity == identity:
                self._prepared_work = prepared
        self.on_log(
            f"[work] prepared job={prepared.job_id} epoch={prepared.epoch} height={prepared.block_height} "
            f"algo={prepared.algorithm} pow_hash={prepared.pow_hash_hex} seed_hash={prepared.seed_hash_hex}"
        )
        return prepared

    def _reserve_nonce_window(self, count: int) -> int:
        count = max(1, int(count))
        max_nonce_space = 1 << 64
        with self._work_lock:
            start_nonce = int(self._nonce_cursor)
            next_nonce = start_nonce + count
            if next_nonce >= max_nonce_space:
                start_nonce = 0
                next_nonce = count
                self._nonce_cursor = next_nonce
                self.on_log("[worker] nonce space wrapped; restarting from 0")
            else:
                self._nonce_cursor = next_nonce
            return start_nonce

    def _share_key(self, identity: str, share: EtcCandidateShare) -> str:
        return "|".join(
            [
                identity,
                str(share.job_id or "").strip(),
                str(share.nonce_hex or "").strip().lower(),
                str(share.mix_digest_hex or "").strip().lower(),
            ]
        )

    def _is_duplicate_share(self, identity: str, share: EtcCandidateShare) -> bool:
        key = self._share_key(identity, share)
        with self._work_lock:
            return key in self._submitted_share_keys

    def _mark_share_submitted(self, identity: str, share: EtcCandidateShare) -> None:
        key = self._share_key(identity, share)
        with self._work_lock:
            self._submitted_share_keys.add(key)

    def _maybe_log_hashrate(self, hashrate_hs: float, scan_count: int, elapsed_s: float, now: float) -> None:
        if now - self._last_hashrate_log_at < 3.0:
            return
        self._last_hashrate_log_at = now
        current_text = self._format_hashrate(hashrate_hs)
        instant_hs = float(scan_count) / elapsed_s if elapsed_s > 0 else 0.0
        instant_text = self._format_hashrate(instant_hs)
        self.on_log(
            f"[hashrate] current={current_text} instant={instant_text} "
            f"window=30s scanned={scan_count} elapsed={elapsed_s:.6f}s scanner={self._scanner_name}"
        )

    @staticmethod
    def _format_hashrate(value_hs: float) -> str:
        value = float(max(0.0, value_hs))
        units = ["H/s", "kH/s", "MH/s", "GH/s", "TH/s"]
        unit_index = 0
        while value >= 1000.0 and unit_index < len(units) - 1:
            value /= 1000.0
            unit_index += 1
        return f"{value:.3f} {units[unit_index]}"