from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

try:
    import pyopencl as cl
except Exception:
    cl = None

from etc_models import EtcCandidateShare, EtcMinerConfig, EtcPreparedWork
from etc_native import EthereumClassicNativeBridge
from etc_utils import bytes_to_hex0x


ETHASH_ITEM_BYTES = 64
ETHASH_PAGE_BYTES = 128
ETHASH_PAGE_ITEMS = ETHASH_PAGE_BYTES // ETHASH_ITEM_BYTES
MAX_DAG_SEGMENTS = 8


@dataclass
class OpenCLDeviceInfo:
    platform_index: int
    device_index: int
    platform_name: str
    device_name: str


def _resolve_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(os.path.dirname(__file__), path))


class OpenCLEtchashScanner:
    name = "opencl"

    def __init__(
        self,
        config: EtcMinerConfig,
        on_log: Callable[[str], None],
        native: Optional[EthereumClassicNativeBridge] = None,
    ) -> None:
        self.config = config
        self.on_log = on_log
        self.native = native

        self.ctx = None
        self.queue = None
        self.program = None
        self.device = None
        self.kernel = None

        self._selected_mode = ""   # "light" or "full"
        self._selected_kernel_name = ""
        self._effective_local_work_size: Optional[int] = None

        self._epoch_ctx_handle: Optional[int] = None
        self._epoch_ctx_epoch: Optional[int] = None
        self._epoch_ctx_mode: int = 0

        self._cache_epoch: Optional[int] = None
        self._cache_size_bytes: int = 0
        self._cache_items: int = 0
        self._full_dataset_items: int = 0
        self._cache_buf = None

        self._dag_epoch: Optional[int] = None
        self._dag_size_bytes: int = 0
        self._dag_items: int = 0
        self._dag_segments: list[tuple[object, int, int]] = []
        self._dummy_dag_buf = None

        self.is_real_hashing = False

    @staticmethod
    def list_devices() -> list[OpenCLDeviceInfo]:
        if cl is None:
            return []
        out: list[OpenCLDeviceInfo] = []
        for p_idx, platform in enumerate(cl.get_platforms()):
            for d_idx, device in enumerate(platform.get_devices()):
                out.append(
                    OpenCLDeviceInfo(
                        platform_index=p_idx,
                        device_index=d_idx,
                        platform_name=platform.name.strip(),
                        device_name=device.name.strip(),
                    )
                )
        return out

    def _detect_mode_from_kernel_path(self) -> tuple[str, str]:
        kernel_path = str(self.config.kernel_path or "").strip()
        base = os.path.basename(kernel_path).lower()

        if "full" in base:
            return "full", str(
                getattr(self.config, "opencl_full_kernel_name", "etc_hashimoto_scan_full")
                or "etc_hashimoto_scan_full"
            ).strip()

        return "light", str(
            getattr(self.config, "opencl_light_kernel_name", "etc_hashimoto_scan")
            or "etc_hashimoto_scan"
        ).strip()

    def initialize(self) -> None:
        if cl is None:
            raise RuntimeError("pyopencl is not installed")
        if self.native is None or not self.native.available:
            raise RuntimeError("OpenCL backend requires native ETChash DLL")
        if not self.native.can_hash_full:
            raise RuntimeError("OpenCL backend requires DLL export etc_hash_full for verification")

        loader = _resolve_path(self.config.opencl_loader)
        try:
            if os.name == "nt":
                import ctypes
                ctypes.WinDLL(loader)
            else:
                import ctypes
                ctypes.CDLL(loader)
        except Exception:
            pass

        kernel_path = _resolve_path(self.config.kernel_path)
        with open(kernel_path, "r", encoding="utf-8") as fh:
            src = fh.read()

        platforms = cl.get_platforms()
        if not platforms:
            raise RuntimeError("No OpenCL platforms found")

        p_idx = int(self.config.platform_index)
        if p_idx < 0 or p_idx >= len(platforms):
            raise RuntimeError(f"Invalid platform_index={p_idx}; available={len(platforms)}")

        platform = platforms[p_idx]
        devices = platform.get_devices()
        if not devices:
            raise RuntimeError(f"No OpenCL devices found on platform {platform.name!r}")

        d_idx = int(self.config.device_index)
        if d_idx < 0 or d_idx >= len(devices):
            raise RuntimeError(f"Invalid device_index={d_idx}; available={len(devices)}")

        self.device = devices[d_idx]
        self.ctx = cl.Context(devices=[self.device])
        self.queue = cl.CommandQueue(self.ctx, self.device)

        try:
            program = cl.Program(self.ctx, src)
            self.program = program.build(options=self.config.build_options)
        except Exception as exc:
            build_log_parts: list[str] = []
            try:
                if program is not None:
                    for dev in self.ctx.devices:
                        log_text = program.get_build_info(dev, cl.program_build_info.LOG)
                        if log_text and str(log_text).strip():
                            build_log_parts.append(f"[{dev.name.strip()}]\n{str(log_text).strip()}")
            except Exception:
                pass

            if build_log_parts:
                self.on_log("[opencl] build log:\n" + "\n\n".join(build_log_parts))
            raise RuntimeError(f"OpenCL build failed: {exc}") from exc

        self._selected_mode, self._selected_kernel_name = self._detect_mode_from_kernel_path()

        self.kernel = self._try_make_kernel(self._selected_kernel_name)
        if self.kernel is None:
            raise RuntimeError(
                f"Kernel {self._selected_kernel_name!r} was not found in {os.path.basename(kernel_path)!r}"
            )

        if self._selected_mode == "full":
            if not self.native.has_full_dag_exports:
                raise RuntimeError("Full kernel selected, but DLL full-DAG exports are unavailable")
            if not self.native.has_full_dag_copy:
                raise RuntimeError("Full kernel selected, but DLL export etc_copy_full_dag_bytes is unavailable")
        else:
            if not self.native.has_light_cache_support:
                raise RuntimeError("Light kernel selected, but DLL light-cache exports are unavailable")
            if not self.native.has_light_cache_copy:
                raise RuntimeError("Light kernel selected, but DLL export etc_copy_light_cache_bytes is unavailable")

        self._effective_local_work_size = self._choose_local_work_size_for_kernel(
            self.kernel,
            self._selected_kernel_name,
        )

        if self._selected_mode == "full":
            mf = cl.mem_flags
            self._dummy_dag_buf = cl.Buffer(
                self.ctx,
                mf.READ_ONLY | mf.COPY_HOST_PTR,
                hostbuf=np.zeros((ETHASH_PAGE_BYTES,), dtype=np.uint8),
            )

        self.is_real_hashing = True
        self.on_log(
            f"[opencl] initialized platform={platform.name.strip()} device={self.device.name.strip()} "
            f"mode={self._selected_mode} kernel={self._selected_kernel_name} "
            f"source={os.path.basename(kernel_path)}"
        )

    def _try_make_kernel(self, kernel_name: str):
        if self.program is None:
            return None
        try:
            return cl.Kernel(self.program, kernel_name)
        except Exception:
            return None

    def _choose_local_work_size_for_kernel(self, kernel, kernel_name: str) -> int:
        if cl is None or kernel is None or self.device is None:
            return max(1, int(self.config.local_work_size or 64))

        requested = self.config.local_work_size
        kernel_max = 1
        preferred_multiple = 1

        try:
            kernel_max = int(
                kernel.get_work_group_info(
                    cl.kernel_work_group_info.WORK_GROUP_SIZE,
                    self.device,
                )
            )
        except Exception:
            kernel_max = 1

        try:
            preferred_multiple = int(
                kernel.get_work_group_info(
                    cl.kernel_work_group_info.PREFERRED_WORK_GROUP_SIZE_MULTIPLE,
                    self.device,
                )
            )
        except Exception:
            preferred_multiple = 1

        if requested is None or int(requested) <= 0:
            chosen = min(128, max(1, kernel_max))
        else:
            chosen = min(max(1, int(requested)), max(1, kernel_max))

        if preferred_multiple > 1 and chosen >= preferred_multiple:
            chosen = max(preferred_multiple, (chosen // preferred_multiple) * preferred_multiple)

        chosen = max(1, min(chosen, max(1, kernel_max)))

        self.on_log(
            f"[opencl] workgroup kernel={kernel_name} requested={requested if requested is not None else 'auto'} "
            f"chosen={chosen} kernel_max={kernel_max} preferred_multiple={preferred_multiple}"
        )
        return chosen

    @staticmethod
    def _round_up(value: int, multiple: int) -> int:
        if multiple <= 0:
            return value
        return ((value + multiple - 1) // multiple) * multiple

    @staticmethod
    def _nonce_hex(nonce: int) -> str:
        return f"0x{int(nonce) & 0xFFFFFFFFFFFFFFFF:016x}"

    def _release_cache(self) -> None:
        self._cache_buf = None
        self._cache_epoch = None
        self._cache_size_bytes = 0
        self._cache_items = 0
        self._full_dataset_items = 0

    def _release_dag_segments(self) -> None:
        self._dag_segments.clear()
        self._dag_epoch = None
        self._dag_size_bytes = 0
        self._dag_items = 0

    def _ensure_epoch_context(self, work: EtcPreparedWork) -> int:
        epoch = int(work.epoch)
        block_height = int(getattr(work, "block_height", 0) or 0)

        if self._epoch_ctx_handle and self._epoch_ctx_epoch == epoch:
            return self._epoch_ctx_handle

        self._release_cache()
        self._release_dag_segments()

        if self._epoch_ctx_handle:
            self.native.destroy_epoch_context_full(self._epoch_ctx_handle)
            self._epoch_ctx_handle = None
            self._epoch_ctx_epoch = None
            self._epoch_ctx_mode = 0

        if self._selected_mode == "full":
            self.on_log(f"[opencl] building FULL epoch context epoch={epoch} height={block_height}")
            if block_height > 0:
                self._epoch_ctx_handle = self.native.create_epoch_context_full_from_height(block_height)
            else:
                self._epoch_ctx_handle = self.native.create_epoch_context_full(epoch)
        else:
            self.on_log(f"[opencl] building FLEXIBLE epoch context epoch={epoch} height={block_height}")
            if block_height > 0:
                self._epoch_ctx_handle = self.native.create_epoch_context_flexible_from_height(block_height)
            else:
                self._epoch_ctx_handle = self.native.create_epoch_context_flexible(epoch)

        self._epoch_ctx_epoch = epoch
        self._epoch_ctx_mode = int(self.native.context_mode(self._epoch_ctx_handle))

        if self._selected_mode == "full" and self._epoch_ctx_mode != 2:
            raise RuntimeError(f"Full kernel selected but context mode={self._epoch_ctx_mode}")
        if self._selected_mode == "light" and self._epoch_ctx_mode not in (1, 2):
            raise RuntimeError(f"Light kernel selected but context mode={self._epoch_ctx_mode}")

        return self._epoch_ctx_handle

    def _split_dag_layout(self, dag_items: int, segment_limit_bytes: int) -> list[tuple[int, int]]:
        if dag_items <= 0:
            raise RuntimeError("DAG item count must be > 0")
        if segment_limit_bytes < ETHASH_PAGE_BYTES:
            raise RuntimeError(
                f"OpenCL max allocation is too small for even one Ethash page: {segment_limit_bytes} bytes"
            )

        max_items_per_segment = max(1, int(segment_limit_bytes // ETHASH_ITEM_BYTES))
        if max_items_per_segment >= ETHASH_PAGE_ITEMS:
            max_items_per_segment -= max_items_per_segment % ETHASH_PAGE_ITEMS
        max_items_per_segment = max(ETHASH_PAGE_ITEMS, max_items_per_segment)

        layout: list[tuple[int, int]] = []
        cursor = 0
        remaining = int(dag_items)

        while remaining > 0:
            items = min(remaining, max_items_per_segment)

            if remaining > items and items >= ETHASH_PAGE_ITEMS:
                items -= items % ETHASH_PAGE_ITEMS
                if items <= 0:
                    items = ETHASH_PAGE_ITEMS

            if items <= 0:
                raise RuntimeError("Failed to split DAG into valid OpenCL segments")

            layout.append((cursor, items))
            cursor += items
            remaining -= items

        if len(layout) > MAX_DAG_SEGMENTS:
            raise RuntimeError(
                f"DAG requires {len(layout)} buffers, but kernel supports only {MAX_DAG_SEGMENTS}; "
                f"device max_mem_alloc_size={segment_limit_bytes}"
            )

        return layout

    def _ensure_full_dag_uploaded(self, work: EtcPreparedWork) -> int:
        if cl is None:
            raise RuntimeError("pyopencl is not installed")
        if self.ctx is None or self.queue is None or self.device is None:
            raise RuntimeError("OpenCL backend has not been initialized")
        if self.kernel is None or self._selected_mode != "full":
            raise RuntimeError("Full-DAG OpenCL mode is not selected")

        handle = self._ensure_epoch_context(work)
        if self.native.context_mode(handle) != 2 or not self.native.is_opencl_ready(handle):
            raise RuntimeError("Context is not FULL")

        epoch = int(work.epoch)
        if self._dag_segments and self._dag_epoch == epoch:
            return handle

        self._release_dag_segments()
        self._release_cache()

        _, dag_size_bytes, dag_items = self.native.get_dag_info(handle)

        if dag_size_bytes <= 0 or dag_items <= 0:
            raise RuntimeError(
                f"Invalid full DAG info: dag_size_bytes={dag_size_bytes} dag_items={dag_items}"
            )

        device_global_mem = int(getattr(self.device, "global_mem_size", 0) or 0)
        device_max_alloc = int(getattr(self.device, "max_mem_alloc_size", 0) or 0)

        if device_global_mem > 0 and dag_size_bytes > device_global_mem:
            raise RuntimeError(
                f"DAG is larger than device global memory: dag={dag_size_bytes} device_global_mem={device_global_mem}"
            )
        if device_max_alloc <= 0:
            raise RuntimeError("Could not query device max_mem_alloc_size")

        segment_limit_bytes = max(ETHASH_PAGE_BYTES, int(device_max_alloc * 0.95))
        layout = self._split_dag_layout(int(dag_items), segment_limit_bytes)

        self.on_log(
            f"[opencl] uploading FULL DAG epoch={epoch} bytes={dag_size_bytes} items={dag_items} "
            f"segments={len(layout)} max_alloc={device_max_alloc}"
        )

        mf = cl.mem_flags
        uploaded_segments: list[tuple[object, int, int]] = []

        copy_chunk_bytes = int(getattr(self.config, "opencl_copy_chunk_bytes", 16 * 1024 * 1024))
        copy_chunk_bytes = max(1024 * 1024, copy_chunk_bytes)

        try:
            for seg_index, (base_item, item_count) in enumerate(layout):
                start_byte = int(base_item) * ETHASH_ITEM_BYTES
                seg_size = int(item_count) * ETHASH_ITEM_BYTES

                seg_buf = cl.Buffer(self.ctx, mf.READ_ONLY, size=seg_size)

                copied = 0
                while copied < seg_size:
                    step = min(copy_chunk_bytes, seg_size - copied)
                    chunk = self.native.copy_full_dag_bytes(handle, start_byte + copied, step)
                    chunk_np = np.frombuffer(chunk, dtype=np.uint8)
                    cl.enqueue_copy(
                        self.queue,
                        seg_buf,
                        chunk_np,
                        device_offset=copied,
                        is_blocking=True,
                    )
                    copied += step

                uploaded_segments.append((seg_buf, int(base_item), int(item_count)))
                self.on_log(
                    f"[opencl] FULL DAG segment {seg_index + 1}/{len(layout)} "
                    f"base_item={base_item} items={item_count} bytes={seg_size}"
                )

            self.queue.finish()
        except Exception:
            uploaded_segments.clear()
            raise

        self._dag_segments = uploaded_segments
        self._dag_epoch = epoch
        self._dag_size_bytes = int(dag_size_bytes)
        self._dag_items = int(dag_items)
        return handle

    def _ensure_cache_uploaded(self, work: EtcPreparedWork) -> int:
        if cl is None:
            raise RuntimeError("pyopencl is not installed")
        if self.ctx is None or self.queue is None or self.device is None:
            raise RuntimeError("OpenCL backend has not been initialized")
        if self.kernel is None or self._selected_mode != "light":
            raise RuntimeError("Light-cache OpenCL mode is not selected")

        handle = self._ensure_epoch_context(work)
        epoch = int(work.epoch)

        if self._cache_buf is not None and self._cache_epoch == epoch:
            return handle

        self._release_cache()

        _, cache_size_bytes, cache_items = self.native.get_light_cache_info(handle)
        _, dag_size_bytes, dag_items = self.native.get_dag_info(handle)

        if cache_size_bytes <= 0 or cache_items <= 0:
            raise RuntimeError(
                f"Invalid light cache info: cache_size_bytes={cache_size_bytes} cache_items={cache_items}"
            )

        device_global_mem = int(getattr(self.device, "global_mem_size", 0) or 0)
        device_max_alloc = int(getattr(self.device, "max_mem_alloc_size", 0) or 0)

        if device_max_alloc > 0 and cache_size_bytes > device_max_alloc:
            raise RuntimeError(
                f"Light cache exceeds device max allocation: cache={cache_size_bytes} max_alloc={device_max_alloc}"
            )
        if device_global_mem > 0 and cache_size_bytes > device_global_mem:
            raise RuntimeError(
                f"Light cache exceeds device global memory: cache={cache_size_bytes} global_mem={device_global_mem}"
            )

        cache_bytes = self.native.copy_light_cache_bytes(handle, 0, int(cache_size_bytes))
        cache_np = np.frombuffer(cache_bytes, dtype=np.uint8).copy()

        mf = cl.mem_flags
        self._cache_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=cache_np)
        self._cache_epoch = epoch
        self._cache_size_bytes = int(cache_size_bytes)
        self._cache_items = int(cache_items)
        self._full_dataset_items = int(dag_items)

        self.on_log(
            f"[opencl] uploaded LIGHT cache epoch={epoch} bytes={self._cache_size_bytes} "
            f"items={self._cache_items} dataset_items={self._full_dataset_items} "
            f"logical_dag_bytes={int(dag_size_bytes)}"
        )
        return handle

    def _postprocess_results(
        self,
        work: EtcPreparedWork,
        handle: int,
        out_count: np.ndarray,
        out_nonces: np.ndarray,
        out_mix: np.ndarray,
        out_hash: np.ndarray,
        max_results: int,
    ) -> list[EtcCandidateShare]:
        found_count_raw = int(out_count[0])
        found_count = min(found_count_raw, max_results)

        if found_count_raw > max_results:
            self.on_log(f"[opencl] candidate overflow found={found_count_raw} kept={max_results}")

        if found_count <= 0:
            return []

        results: list[EtcCandidateShare] = []
        for i in range(found_count):
            nonce = int(out_nonces[i])
            mix32 = bytes(out_mix[i].tolist())
            result32 = bytes(out_hash[i].tolist())

            if self.config.opencl_verify_candidates:
                expected_mix32, expected_result32 = self.native.hash_full(
                    handle=handle,
                    pow_hash32=work.pow_hash32,
                    nonce=nonce,
                )
                if expected_mix32 != mix32 or expected_result32 != result32:
                    self.on_log(
                        f"[opencl] dropping mismatched candidate nonce=0x{nonce:016x} "
                        f"gpu_hash={bytes_to_hex0x(result32)} cpu_hash={bytes_to_hex0x(expected_result32)}"
                    )
                    continue
                mix32 = expected_mix32
                result32 = expected_result32

            if not self.native.hash_meets_target_be(result32, work.target32_be):
                continue

            results.append(
                EtcCandidateShare(
                    job_id=work.job_id,
                    nonce_hex=self._nonce_hex(nonce),
                    mix_digest_hex=bytes_to_hex0x(mix32),
                    result_hash_hex=bytes_to_hex0x(result32),
                    backend=self.name,
                )
            )

        return results

    def _scan_light(
        self,
        work: EtcPreparedWork,
        handle: int,
        start_nonce: int,
        count: int,
        max_results: int,
    ) -> list[EtcCandidateShare]:
        mf = cl.mem_flags

        pow_hash_arr = np.frombuffer(work.pow_hash32, dtype=np.uint8)
        seed_hash_arr = np.frombuffer(work.seed_hash32, dtype=np.uint8)
        target_arr = np.frombuffer(work.target32_be, dtype=np.uint8)

        out_count = np.zeros((1,), dtype=np.uint32)
        out_nonces = np.zeros((max_results,), dtype=np.uint64)
        out_mix = np.zeros((max_results, 32), dtype=np.uint8)
        out_hash = np.zeros((max_results, 32), dtype=np.uint8)

        pow_hash_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=pow_hash_arr)
        seed_hash_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=seed_hash_arr)
        target_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=target_arr)

        out_count_buf = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=out_count)
        out_nonces_buf = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=out_nonces)
        out_mix_buf = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=out_mix)
        out_hash_buf = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=out_hash)

        lws = int(self._effective_local_work_size or 1)
        gws = self._round_up(count, lws)

        evt = self.kernel(
            self.queue,
            (gws,),
            (lws,),
            self._cache_buf,
            np.uint64(self._cache_size_bytes),
            np.uint64(self._cache_items),
            np.uint64(self._full_dataset_items),
            pow_hash_buf,
            seed_hash_buf,
            target_buf,
            np.uint64(int(start_nonce) & 0xFFFFFFFFFFFFFFFF),
            np.uint32(count),
            np.uint32(max_results),
            out_count_buf,
            out_nonces_buf,
            out_mix_buf,
            out_hash_buf,
        )
        evt.wait()

        cl.enqueue_copy(self.queue, out_count, out_count_buf).wait()
        if int(out_count[0]) <= 0:
            return []

        cl.enqueue_copy(self.queue, out_nonces, out_nonces_buf).wait()
        cl.enqueue_copy(self.queue, out_mix, out_mix_buf).wait()
        cl.enqueue_copy(self.queue, out_hash, out_hash_buf).wait()

        return self._postprocess_results(
            work=work,
            handle=handle,
            out_count=out_count,
            out_nonces=out_nonces,
            out_mix=out_mix,
            out_hash=out_hash,
            max_results=max_results,
        )

    def _scan_full(
        self,
        work: EtcPreparedWork,
        handle: int,
        start_nonce: int,
        count: int,
        max_results: int,
    ) -> list[EtcCandidateShare]:
        mf = cl.mem_flags

        pow_hash_arr = np.frombuffer(work.pow_hash32, dtype=np.uint8)
        seed_hash_arr = np.frombuffer(work.seed_hash32, dtype=np.uint8)
        target_arr = np.frombuffer(work.target32_be, dtype=np.uint8)

        out_count = np.zeros((1,), dtype=np.uint32)
        out_nonces = np.zeros((max_results,), dtype=np.uint64)
        out_mix = np.zeros((max_results, 32), dtype=np.uint8)
        out_hash = np.zeros((max_results, 32), dtype=np.uint8)

        pow_hash_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=pow_hash_arr)
        seed_hash_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=seed_hash_arr)
        target_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=target_arr)

        out_count_buf = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=out_count)
        out_nonces_buf = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=out_nonces)
        out_mix_buf = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=out_mix)
        out_hash_buf = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=out_hash)

        lws = int(self._effective_local_work_size or 1)
        gws = self._round_up(count, lws)

        kernel_args: list[object] = []
        for i in range(MAX_DAG_SEGMENTS):
            if i < len(self._dag_segments):
                seg_buf, seg_base_item, seg_item_count = self._dag_segments[i]
            else:
                seg_buf, seg_base_item, seg_item_count = self._dummy_dag_buf, 0, 0

            kernel_args.extend(
                [
                    seg_buf,
                    np.uint64(int(seg_base_item)),
                    np.uint64(int(seg_item_count)),
                ]
            )

        kernel_args.extend(
            [
                np.uint64(self._dag_size_bytes),
                np.uint64(self._dag_items),
                pow_hash_buf,
                seed_hash_buf,
                target_buf,
                np.uint64(int(start_nonce) & 0xFFFFFFFFFFFFFFFF),
                np.uint32(count),
                np.uint32(max_results),
                out_count_buf,
                out_nonces_buf,
                out_mix_buf,
                out_hash_buf,
            ]
        )

        evt = self.kernel(
            self.queue,
            (gws,),
            (lws,),
            *kernel_args,
        )
        evt.wait()

        cl.enqueue_copy(self.queue, out_count, out_count_buf).wait()
        if int(out_count[0]) <= 0:
            return []

        cl.enqueue_copy(self.queue, out_nonces, out_nonces_buf).wait()
        cl.enqueue_copy(self.queue, out_mix, out_mix_buf).wait()
        cl.enqueue_copy(self.queue, out_hash, out_hash_buf).wait()

        return self._postprocess_results(
            work=work,
            handle=handle,
            out_count=out_count,
            out_nonces=out_nonces,
            out_mix=out_mix,
            out_hash=out_hash,
            max_results=max_results,
        )

    def scan(
        self,
        work: EtcPreparedWork,
        start_nonce: int,
        count: int,
        max_results: int,
    ) -> list[EtcCandidateShare]:
        if cl is None:
            raise RuntimeError("pyopencl is not installed")
        if self.ctx is None or self.queue is None or self.program is None:
            raise RuntimeError("OpenCL backend has not been initialized")
        if self.native is None or not self.native.available:
            raise RuntimeError("Native ETChash DLL is not available for OpenCL verification")

        count = max(1, int(count))
        max_results = max(1, int(max_results))

        if self._selected_mode == "full":
            handle = self._ensure_full_dag_uploaded(work)
            return self._scan_full(work, handle, start_nonce, count, max_results)

        handle = self._ensure_cache_uploaded(work)
        return self._scan_light(work, handle, start_nonce, count, max_results)

    def close(self) -> None:
        self._release_cache()
        self._release_dag_segments()
        self._dummy_dag_buf = None

        if self.native is not None and self._epoch_ctx_handle:
            try:
                self.native.destroy_epoch_context_full(self._epoch_ctx_handle)
            except Exception:
                pass

        self._epoch_ctx_handle = None
        self._epoch_ctx_epoch = None
        self._epoch_ctx_mode = 0

        self.kernel = None
        self.program = None
        self.queue = None
        self.ctx = None
        self.device = None
        self.is_real_hashing = False