from __future__ import annotations

from typing import Callable, Optional

from etc_models import EtcCandidateShare, EtcMinerConfig, EtcPreparedWork
from etc_native import EthereumClassicNativeBridge
from etc_utils import bytes_to_hex0x


class _BaseNativeContextScanner:
    def __init__(
        self,
        config: EtcMinerConfig,
        on_log: Callable[[str], None],
        native: Optional[EthereumClassicNativeBridge] = None,
        require_full_context: bool = False,
    ) -> None:
        self.config = config
        self.on_log = on_log
        self.native = native
        self.require_full_context = bool(require_full_context)
        self.is_real_hashing = bool(native and native.available)

        self._ctx_handle: int | None = None
        self._ctx_epoch: int | None = None
        self._ctx_mode: int = 0

    def close(self) -> None:
        if self.native is not None and self._ctx_handle:
            self.native.destroy_epoch_context_full(self._ctx_handle)
        self._ctx_handle = None
        self._ctx_epoch = None
        self._ctx_mode = 0

    def _create_context(self, epoch: int, block_height: int) -> int:
        if self.native is None or not self.native.available:
            raise RuntimeError("Native ETChash bridge is not available")

        # OpenCL must require full context.
        if self.require_full_context:
            if block_height > 0:
                return self.native.create_epoch_context_full_from_height(block_height)
            return self.native.create_epoch_context_full(epoch)

        # Python/native must allow light mode.
        if getattr(self.native, "has_flexible_context", False):
            if block_height > 0:
                return self.native.create_epoch_context_flexible_from_height(block_height)
            return self.native.create_epoch_context_flexible(epoch)

        # Backward-compatible fallback if DLL is older.
        self.on_log("[native] flexible context exports not found; falling back to full context API")
        if block_height > 0:
            return self.native.create_epoch_context_full_from_height(block_height)
        return self.native.create_epoch_context_full(epoch)

    def _ensure_context(self, epoch: int, block_height: int = 0) -> int:
        if self.native is None or not self.native.available:
            raise RuntimeError("Native ETChash bridge is not available")

        epoch = int(epoch)
        block_height = int(block_height or 0)

        if self._ctx_handle and self._ctx_epoch == epoch:
            return self._ctx_handle

        if self._ctx_handle:
            self.native.destroy_epoch_context_full(self._ctx_handle)
            self._ctx_handle = None
            self._ctx_epoch = None
            self._ctx_mode = 0

        if self.require_full_context:
            self.on_log(f"[native] building FULL epoch context epoch={epoch} height={block_height}")
        else:
            self.on_log(f"[native] building FLEXIBLE epoch context epoch={epoch} height={block_height}")

        self._ctx_handle = self._create_context(epoch, block_height)
        self._ctx_epoch = epoch
        self._ctx_mode = int(self.native.context_mode(self._ctx_handle))

        if self._ctx_mode == 2:
            self.on_log(f"[native] epoch context ready mode=full epoch={epoch}")
        elif self._ctx_mode == 1:
            self.on_log(f"[native] epoch context ready mode=light epoch={epoch}")
        else:
            self.on_log(f"[native] epoch context ready mode=unknown({self._ctx_mode}) epoch={epoch}")

        if self.require_full_context and self._ctx_mode != 2:
            raise RuntimeError(f"full context required but got mode={self._ctx_mode}")

        return self._ctx_handle

    @staticmethod
    def _nonce_hex(nonce: int) -> str:
        return f"0x{int(nonce) & 0xFFFFFFFFFFFFFFFF:016x}"


class NativeEtcScanner(_BaseNativeContextScanner):
    name = "native"

    def __init__(self, config: EtcMinerConfig, on_log: Callable[[str], None], native=None) -> None:
        super().__init__(config, on_log, native=native, require_full_context=False)

    def initialize(self) -> None:
        if self.native is None or not self.native.available or not self.native.can_search_full:
            raise RuntimeError("Native backend requires DLL support for etc_search_full")
        self.is_real_hashing = True
        self.on_log("[native] ETChash native search_full scanner ready")

    def scan(
        self,
        work: EtcPreparedWork,
        start_nonce: int,
        count: int,
        max_results: int,
    ) -> list[EtcCandidateShare]:
        if self.native is None or not self.native.available:
            raise RuntimeError("Native ETChash bridge is not available")

        handle = self._ensure_context(work.epoch, getattr(work, "block_height", 0))

        results: list[EtcCandidateShare] = []
        remaining = max(0, int(count))
        nonce_cursor = int(start_nonce) & 0xFFFFFFFFFFFFFFFF

        if self._ctx_mode == 1:
            chunk_size = max(1, int(getattr(self.config, "native_light_chunk_nonces", 256)))
        else:
            chunk_size = max(1, int(getattr(self.config, "native_full_chunk_nonces", 4096)))

        while remaining > 0 and len(results) < max(1, int(max_results)):
            step = min(remaining, chunk_size)
            row = self.native.search_full(
                handle=handle,
                pow_hash32=work.pow_hash32,
                boundary32_be=work.target32_be,
                start_nonce=nonce_cursor,
                iterations=step,
            )
            if row is None:
                nonce_cursor = (nonce_cursor + step) & 0xFFFFFFFFFFFFFFFF
                remaining -= step
                continue

            found_nonce, mix_digest32, final_hash32 = row
            results.append(
                EtcCandidateShare(
                    job_id=work.job_id,
                    nonce_hex=self._nonce_hex(found_nonce),
                    mix_digest_hex=bytes_to_hex0x(mix_digest32),
                    result_hash_hex=bytes_to_hex0x(final_hash32),
                    backend=self.name,
                )
            )

            consumed = max(1, (found_nonce - nonce_cursor) + 1)
            nonce_cursor = (found_nonce + 1) & 0xFFFFFFFFFFFFFFFF
            remaining -= consumed

        return results


class PythonEtcScanner(_BaseNativeContextScanner):
    name = "python"

    def __init__(self, config: EtcMinerConfig, on_log: Callable[[str], None], native=None) -> None:
        super().__init__(config, on_log, native=native, require_full_context=False)

    def initialize(self) -> None:
        if self.native is None or not self.native.available or not self.native.can_hash_full:
            raise RuntimeError("Python backend requires DLL support for etc_hash_full")
        self.is_real_hashing = True
        self.on_log("[python] ETChash python-loop scanner ready (real hashing via native hash_full, flexible ctx)")

    def scan(
        self,
        work: EtcPreparedWork,
        start_nonce: int,
        count: int,
        max_results: int,
    ) -> list[EtcCandidateShare]:
        if self.native is None or not self.native.available:
            raise RuntimeError("Native ETChash bridge is not available")

        handle = self._ensure_context(work.epoch, getattr(work, "block_height", 0))
        results: list[EtcCandidateShare] = []

        nonce = int(start_nonce) & 0xFFFFFFFFFFFFFFFF
        remaining = max(0, int(count))
        step_cap = max(1, int(getattr(self.config, "python_chunk_nonces", 64)))

        while remaining > 0 and len(results) < max(1, int(max_results)):
            step = min(remaining, step_cap)
            for _ in range(step):
                mix_digest32, final_hash32 = self.native.hash_full(
                    handle=handle,
                    pow_hash32=work.pow_hash32,
                    nonce=nonce,
                )
                if self.native.hash_meets_target_be(final_hash32, work.target32_be):
                    results.append(
                        EtcCandidateShare(
                            job_id=work.job_id,
                            nonce_hex=self._nonce_hex(nonce),
                            mix_digest_hex=bytes_to_hex0x(mix_digest32),
                            result_hash_hex=bytes_to_hex0x(final_hash32),
                            backend=self.name,
                        )
                    )
                    if len(results) >= max(1, int(max_results)):
                        break
                nonce = (nonce + 1) & 0xFFFFFFFFFFFFFFFF
            remaining -= step

        return results