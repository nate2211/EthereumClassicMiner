from __future__ import annotations

import ctypes
import os
from typing import Callable, Optional

from etc_utils import hash_meets_target_be


U8_P = ctypes.POINTER(ctypes.c_ubyte)
U64_P = ctypes.POINTER(ctypes.c_uint64)
I32_P = ctypes.POINTER(ctypes.c_int32)
INT_P = ctypes.POINTER(ctypes.c_int)
VOID_P = ctypes.c_void_p
VOID_PP = ctypes.POINTER(VOID_P)


def _module_dir() -> str:
    return os.path.abspath(os.path.dirname(__file__))


def _resolve_path(path: str) -> str:
    text = (path or "").strip()
    if not text:
        return os.path.join(_module_dir(), "EthereumClassicProject.dll")
    if os.path.isabs(text):
        return text
    return os.path.abspath(os.path.join(_module_dir(), text))


class EthereumClassicNativeBridge:
    def __init__(self, dll_path: str, on_log: Optional[Callable[[str], None]] = None) -> None:
        self.dll_path = _resolve_path(dll_path)
        self.on_log = on_log or (lambda msg: None)

        self.lib = None
        self.available = False
        self.load_error = ""
        self._dll_dir_handles: list[object] = []

        self._fn_epoch_from_height = None
        self._fn_seedhash_from_height = None
        self._fn_find_epoch_from_seed = None
        self._fn_hash_meets_target_be = None

        self._fn_create_epoch_context_full = None
        self._fn_create_epoch_context_full_from_height = None
        self._fn_create_epoch_context_flexible = None
        self._fn_create_epoch_context_flexible_from_height = None
        self._fn_try_promote_context_to_full = None

        self._fn_destroy_epoch_context_full = None
        self._fn_context_mode = None
        self._fn_is_opencl_ready = None

        self._fn_get_dag_info = None
        self._fn_get_dag_ptr = None
        self._fn_get_light_cache_info = None
        self._fn_get_light_cache_ptr = None

        self._fn_copy_light_cache_bytes = None
        self._fn_copy_full_dag_bytes = None

        self._fn_hash_full = None
        self._fn_search_full = None

        self._fn_last_error_code = None
        self._fn_last_error_message = None

        self.can_hash_full = False
        self.can_search_full = False
        self.has_opencl_support = False
        self.has_context_mode = False
        self.has_flexible_context = False
        self.has_light_cache_support = False
        self.has_full_dag_exports = False
        self.has_light_cache_copy = False
        self.has_full_dag_copy = False

        try:
            if os.name == "nt":
                dll_dir = os.path.dirname(self.dll_path)
                if dll_dir and hasattr(os, "add_dll_directory"):
                    handle = os.add_dll_directory(dll_dir)
                    self._dll_dir_handles.append(handle)
                self.lib = ctypes.WinDLL(self.dll_path)
            else:
                self.lib = ctypes.CDLL(self.dll_path)

            self._bind_functions()

            self.available = bool(
                (
                    self._fn_create_epoch_context_flexible is not None
                    or self._fn_create_epoch_context_full is not None
                )
                and self._fn_hash_full is not None
            )
            self.can_hash_full = self._fn_hash_full is not None
            self.can_search_full = self._fn_search_full is not None
            self.has_context_mode = self._fn_context_mode is not None
            self.has_flexible_context = bool(
                self._fn_create_epoch_context_flexible is not None
                and self._fn_create_epoch_context_flexible_from_height is not None
            )
            self.has_light_cache_support = bool(
                self._fn_get_light_cache_info is not None
                and self._fn_get_light_cache_ptr is not None
            )
            self.has_full_dag_exports = bool(
                self._fn_get_dag_info is not None
                and self._fn_get_dag_ptr is not None
            )
            self.has_light_cache_copy = self._fn_copy_light_cache_bytes is not None
            self.has_full_dag_copy = self._fn_copy_full_dag_bytes is not None

            self.has_opencl_support = bool(
                (self.has_light_cache_support and self.has_light_cache_copy)
                or (self.has_full_dag_exports and self.has_full_dag_copy)
            )

            if self.available:
                parts = [
                    f"hash_full={'yes' if self.can_hash_full else 'no'}",
                    f"search_full={'yes' if self.can_search_full else 'no'}",
                    f"light_cache={'yes' if self.has_light_cache_support else 'no'}",
                    f"light_copy={'yes' if self.has_light_cache_copy else 'no'}",
                    f"full_dag={'yes' if self.has_full_dag_exports else 'no'}",
                    f"full_copy={'yes' if self.has_full_dag_copy else 'no'}",
                    f"context_mode={'yes' if self.has_context_mode else 'no'}",
                    f"flexible_ctx={'yes' if self.has_flexible_context else 'no'}",
                    f"promote_full={'yes' if self._fn_try_promote_context_to_full is not None else 'no'}",
                ]
                self.on_log(f"[native] loaded {self.dll_path} ({', '.join(parts)})")
            else:
                missing = []
                if (
                    self._fn_create_epoch_context_flexible is None
                    and self._fn_create_epoch_context_full is None
                ):
                    missing.append("etc_create_epoch_context_flexible/full")
                if self._fn_hash_full is None:
                    missing.append("etc_hash_full")
                self.load_error = "missing required exports: " + ", ".join(missing)
                self.on_log(f"[native] unavailable: {self.load_error}")
        except Exception as exc:
            self.available = False
            self.lib = None
            self.load_error = str(exc)
            self.on_log(f"[native] unavailable: {exc}")

    def _bind_optional(self, name: str, argtypes, restype):
        if self.lib is None:
            return None
        func = getattr(self.lib, name, None)
        if func is None:
            return None
        func.argtypes = argtypes
        func.restype = restype
        return func

    def _bind_functions(self) -> None:
        if self.lib is None:
            raise RuntimeError("DLL not loaded")

        self._fn_epoch_from_height = self._bind_optional("etc_epoch_from_height", [ctypes.c_uint64], ctypes.c_uint32)
        self._fn_seedhash_from_height = self._bind_optional("etc_seedhash_from_height", [ctypes.c_uint64, U8_P], ctypes.c_int)
        self._fn_find_epoch_from_seed = self._bind_optional("etc_find_epoch_from_seed", [U8_P, I32_P], ctypes.c_int)
        self._fn_hash_meets_target_be = self._bind_optional("etc_hash_meets_target_be", [U8_P, U8_P], ctypes.c_int)

        self._fn_create_epoch_context_full = self._bind_optional("etc_create_epoch_context_full", [ctypes.c_int32, VOID_PP], ctypes.c_int)
        self._fn_create_epoch_context_full_from_height = self._bind_optional("etc_create_epoch_context_full_from_height", [ctypes.c_uint64, VOID_PP], ctypes.c_int)
        self._fn_create_epoch_context_flexible = self._bind_optional("etc_create_epoch_context_flexible", [ctypes.c_int32, VOID_PP], ctypes.c_int)
        self._fn_create_epoch_context_flexible_from_height = self._bind_optional("etc_create_epoch_context_flexible_from_height", [ctypes.c_uint64, VOID_PP], ctypes.c_int)
        self._fn_try_promote_context_to_full = self._bind_optional("etc_try_promote_context_to_full", [VOID_P], ctypes.c_int)

        self._fn_destroy_epoch_context_full = self._bind_optional("etc_destroy_epoch_context_full", [VOID_P], ctypes.c_int)
        self._fn_context_mode = self._bind_optional("etc_context_mode", [VOID_P], ctypes.c_int)
        self._fn_is_opencl_ready = self._bind_optional("etc_is_opencl_ready", [VOID_P], ctypes.c_int)

        self._fn_get_dag_info = self._bind_optional("etc_get_dag_info", [VOID_P, U64_P, U64_P, U64_P], ctypes.c_int)
        self._fn_get_dag_ptr = self._bind_optional("etc_get_dag_ptr", [VOID_P], ctypes.c_uint64)
        self._fn_get_light_cache_info = self._bind_optional("etc_get_light_cache_info", [VOID_P, U64_P, U64_P, U64_P], ctypes.c_int)
        self._fn_get_light_cache_ptr = self._bind_optional("etc_get_light_cache_ptr", [VOID_P], ctypes.c_uint64)

        self._fn_copy_light_cache_bytes = self._bind_optional(
            "etc_copy_light_cache_bytes",
            [VOID_P, ctypes.c_uint64, U8_P, ctypes.c_uint64],
            ctypes.c_int,
        )
        self._fn_copy_full_dag_bytes = self._bind_optional(
            "etc_copy_full_dag_bytes",
            [VOID_P, ctypes.c_uint64, U8_P, ctypes.c_uint64],
            ctypes.c_int,
        )

        self._fn_hash_full = self._bind_optional("etc_hash_full", [VOID_P, U8_P, ctypes.c_uint64, U8_P, U8_P], ctypes.c_int)
        self._fn_search_full = self._bind_optional(
            "etc_search_full",
            [VOID_P, U8_P, U8_P, ctypes.c_uint64, ctypes.c_uint32, U64_P, U8_P, U8_P, INT_P],
            ctypes.c_int,
        )

        self._fn_last_error_code = self._bind_optional("etc_last_error_code", [], ctypes.c_int)
        self._fn_last_error_message = self._bind_optional("etc_last_error_message", [ctypes.c_char_p, ctypes.c_uint32], ctypes.c_uint32)

    @staticmethod
    def _u8_array32(data: bytes):
        if len(data) != 32:
            raise ValueError("expected exactly 32 bytes")
        return (ctypes.c_ubyte * 32).from_buffer_copy(data)

    def _dll_error_suffix(self) -> str:
        parts: list[str] = []

        try:
            if self._fn_last_error_code is not None:
                parts.append(f"code={int(self._fn_last_error_code())}")
        except Exception:
            pass

        try:
            if self._fn_last_error_message is not None:
                buf = ctypes.create_string_buffer(1024)
                self._fn_last_error_message(buf, 1024)
                msg = buf.value.decode("utf-8", errors="replace").strip()
                if msg:
                    parts.append(f"msg={msg}")
        except Exception:
            pass

        if not parts:
            return ""
        return " (" + ", ".join(parts) + ")"

    def epoch_from_height(self, height: int) -> int:
        if self._fn_epoch_from_height is None:
            raise RuntimeError("etc_epoch_from_height is not available in DLL")
        return int(self._fn_epoch_from_height(ctypes.c_uint64(int(height))))

    def seedhash_from_height(self, height: int) -> bytes:
        if self._fn_seedhash_from_height is None:
            raise RuntimeError("etc_seedhash_from_height is not available in DLL")
        out_arr = (ctypes.c_ubyte * 32)()
        rc = self._fn_seedhash_from_height(ctypes.c_uint64(int(height)), out_arr)
        if rc != 0:
            raise RuntimeError(f"etc_seedhash_from_height failed: rc={rc}{self._dll_error_suffix()}")
        return bytes(out_arr)

    def find_epoch_from_seed(self, seed_hash32: bytes) -> int:
        if self._fn_find_epoch_from_seed is None:
            raise RuntimeError("etc_find_epoch_from_seed is not available in DLL")
        seed_arr = self._u8_array32(seed_hash32)
        out_epoch = ctypes.c_int32(-1)
        rc = self._fn_find_epoch_from_seed(seed_arr, ctypes.byref(out_epoch))
        if rc != 0:
            raise RuntimeError(f"etc_find_epoch_from_seed failed: rc={rc}{self._dll_error_suffix()}")
        return int(out_epoch.value)

    def hash_meets_target_be(self, hash32_be: bytes, target32_be: bytes) -> bool:
        if self._fn_hash_meets_target_be is not None:
            hash_arr = self._u8_array32(hash32_be)
            tgt_arr = self._u8_array32(target32_be)
            rc = self._fn_hash_meets_target_be(hash_arr, tgt_arr)
            return int(rc) == 1
        return hash_meets_target_be(hash32_be, int.from_bytes(target32_be, "big", signed=False))

    def create_epoch_context_full(self, epoch: int) -> int:
        if self._fn_create_epoch_context_full is None:
            raise RuntimeError("etc_create_epoch_context_full is not available")
        out_handle = VOID_P()
        rc = self._fn_create_epoch_context_full(ctypes.c_int32(int(epoch)), ctypes.byref(out_handle))
        if rc != 0 or not out_handle.value:
            raise RuntimeError(f"etc_create_epoch_context_full failed: rc={rc}{self._dll_error_suffix()}")
        return int(out_handle.value)

    def create_epoch_context_full_from_height(self, height: int) -> int:
        if self._fn_create_epoch_context_full_from_height is None:
            raise RuntimeError("etc_create_epoch_context_full_from_height is not available")
        out_handle = VOID_P()
        rc = self._fn_create_epoch_context_full_from_height(ctypes.c_uint64(int(height)), ctypes.byref(out_handle))
        if rc != 0 or not out_handle.value:
            raise RuntimeError(f"etc_create_epoch_context_full_from_height failed: rc={rc}{self._dll_error_suffix()}")
        return int(out_handle.value)

    def create_epoch_context_flexible(self, epoch: int) -> int:
        if self._fn_create_epoch_context_flexible is None:
            if self._fn_create_epoch_context_full is None:
                raise RuntimeError("etc_create_epoch_context_flexible is not available")
            return self.create_epoch_context_full(epoch)

        out_handle = VOID_P()
        rc = self._fn_create_epoch_context_flexible(ctypes.c_int32(int(epoch)), ctypes.byref(out_handle))
        if rc != 0 or not out_handle.value:
            raise RuntimeError(f"etc_create_epoch_context_flexible failed: rc={rc}{self._dll_error_suffix()}")
        return int(out_handle.value)

    def create_epoch_context_flexible_from_height(self, height: int) -> int:
        if self._fn_create_epoch_context_flexible_from_height is None:
            if self._fn_create_epoch_context_full_from_height is None:
                raise RuntimeError("etc_create_epoch_context_flexible_from_height is not available")
            return self.create_epoch_context_full_from_height(height)

        out_handle = VOID_P()
        rc = self._fn_create_epoch_context_flexible_from_height(
            ctypes.c_uint64(int(height)),
            ctypes.byref(out_handle),
        )
        if rc != 0 or not out_handle.value:
            raise RuntimeError(f"etc_create_epoch_context_flexible_from_height failed: rc={rc}{self._dll_error_suffix()}")
        return int(out_handle.value)

    def try_promote_context_to_full(self, handle: int) -> bool:
        if not handle:
            return False

        if self._fn_try_promote_context_to_full is not None:
            rc = int(self._fn_try_promote_context_to_full(VOID_P(handle)))
            if rc < 0:
                raise RuntimeError(f"etc_try_promote_context_to_full failed: rc={rc}{self._dll_error_suffix()}")
            if rc == 1:
                return True

        return self.context_mode(handle) == 2 and self.is_opencl_ready(handle)

    def destroy_epoch_context_full(self, handle: int | None) -> None:
        if not handle or self._fn_destroy_epoch_context_full is None:
            return
        try:
            self._fn_destroy_epoch_context_full(VOID_P(handle))
        except Exception:
            pass

    def context_mode(self, handle: int) -> int:
        if self._fn_context_mode is None:
            return 0
        return int(self._fn_context_mode(VOID_P(handle)))

    def is_opencl_ready(self, handle: int) -> bool:
        if self._fn_is_opencl_ready is None:
            return False
        return int(self._fn_is_opencl_ready(VOID_P(handle))) == 1

    def get_dag_info(self, handle: int) -> tuple[int, int, int]:
        if self._fn_get_dag_info is None:
            raise RuntimeError("etc_get_dag_info is not available")
        out_virtual = ctypes.c_uint64(0)
        out_size = ctypes.c_uint64(0)
        out_items = ctypes.c_uint64(0)
        rc = self._fn_get_dag_info(
            VOID_P(handle),
            ctypes.byref(out_virtual),
            ctypes.byref(out_size),
            ctypes.byref(out_items),
        )
        if rc != 0:
            raise RuntimeError(f"etc_get_dag_info failed: rc={rc}{self._dll_error_suffix()}")
        return int(out_virtual.value), int(out_size.value), int(out_items.value)

    def get_light_cache_info(self, handle: int) -> tuple[int, int, int]:
        if self._fn_get_light_cache_info is None:
            raise RuntimeError("etc_get_light_cache_info is not available")
        out_virtual = ctypes.c_uint64(0)
        out_size = ctypes.c_uint64(0)
        out_items = ctypes.c_uint64(0)
        rc = self._fn_get_light_cache_info(
            VOID_P(handle),
            ctypes.byref(out_virtual),
            ctypes.byref(out_size),
            ctypes.byref(out_items),
        )
        if rc != 0:
            raise RuntimeError(f"etc_get_light_cache_info failed: rc={rc}{self._dll_error_suffix()}")
        return int(out_virtual.value), int(out_size.value), int(out_items.value)

    def copy_light_cache_bytes(self, handle: int, offset: int, size: int) -> bytes:
        if self._fn_copy_light_cache_bytes is None:
            raise RuntimeError("etc_copy_light_cache_bytes is not available")
        size = max(0, int(size))
        if size == 0:
            return b""
        out_arr = (ctypes.c_ubyte * size)()
        rc = self._fn_copy_light_cache_bytes(
            VOID_P(handle),
            ctypes.c_uint64(int(offset)),
            out_arr,
            ctypes.c_uint64(size),
        )
        if rc != 0:
            raise RuntimeError(f"etc_copy_light_cache_bytes failed: rc={rc}{self._dll_error_suffix()}")
        return bytes(out_arr)

    def copy_full_dag_bytes(self, handle: int, offset: int, size: int) -> bytes:
        if self._fn_copy_full_dag_bytes is None:
            raise RuntimeError("etc_copy_full_dag_bytes is not available")
        size = max(0, int(size))
        if size == 0:
            return b""
        out_arr = (ctypes.c_ubyte * size)()
        rc = self._fn_copy_full_dag_bytes(
            VOID_P(handle),
            ctypes.c_uint64(int(offset)),
            out_arr,
            ctypes.c_uint64(size),
        )
        if rc != 0:
            raise RuntimeError(f"etc_copy_full_dag_bytes failed: rc={rc}{self._dll_error_suffix()}")
        return bytes(out_arr)

    def hash_full(self, handle: int, pow_hash32: bytes, nonce: int) -> tuple[bytes, bytes]:
        if self._fn_hash_full is None:
            raise RuntimeError("etc_hash_full is not available")
        pow_arr = self._u8_array32(pow_hash32)
        mix_arr = (ctypes.c_ubyte * 32)()
        final_arr = (ctypes.c_ubyte * 32)()
        rc = self._fn_hash_full(
            VOID_P(handle),
            pow_arr,
            ctypes.c_uint64(int(nonce) & 0xFFFFFFFFFFFFFFFF),
            mix_arr,
            final_arr,
        )
        if rc != 0:
            raise RuntimeError(f"etc_hash_full failed: rc={rc}{self._dll_error_suffix()}")
        return bytes(mix_arr), bytes(final_arr)

    def search_full(
        self,
        handle: int,
        pow_hash32: bytes,
        boundary32_be: bytes,
        start_nonce: int,
        iterations: int,
    ) -> Optional[tuple[int, bytes, bytes]]:
        if self._fn_search_full is None:
            raise RuntimeError("etc_search_full is not available")
        pow_arr = self._u8_array32(pow_hash32)
        boundary_arr = self._u8_array32(boundary32_be)
        out_nonce = ctypes.c_uint64(0)
        out_found = ctypes.c_int(0)
        mix_arr = (ctypes.c_ubyte * 32)()
        final_arr = (ctypes.c_ubyte * 32)()
        rc = self._fn_search_full(
            VOID_P(handle),
            pow_arr,
            boundary_arr,
            ctypes.c_uint64(int(start_nonce) & 0xFFFFFFFFFFFFFFFF),
            ctypes.c_uint32(max(0, int(iterations))),
            ctypes.byref(out_nonce),
            mix_arr,
            final_arr,
            ctypes.byref(out_found),
        )
        if rc != 0:
            raise RuntimeError(f"etc_search_full failed: rc={rc}{self._dll_error_suffix()}")
        if int(out_found.value) != 1:
            return None
        return int(out_nonce.value), bytes(mix_arr), bytes(final_arr)

    def close(self) -> None:
        self.lib = None
        self.available = False
        self.can_hash_full = False
        self.can_search_full = False
        self.has_opencl_support = False
        self.has_context_mode = False
        self.has_flexible_context = False
        self.has_light_cache_support = False
        self.has_full_dag_exports = False
        self.has_light_cache_copy = False
        self.has_full_dag_copy = False

        for handle in self._dll_dir_handles:
            try:
                handle.close()
            except Exception:
                pass
        self._dll_dir_handles.clear()