from __future__ import annotations

import json
import queue
import socket
import ssl
import threading
import uuid
from typing import Callable, Optional

from etc_models import EtcCandidateShare, EtcMinerConfig, EtcSession, EtcWorkPackage, SubmitResult
from etc_utils import ensure_0x, mix_digest_normalized, nonce_hex_normalized, parse_eth_getwork_message


class EthereumClassicPoolConnection:
    def __init__(
        self,
        config: EtcMinerConfig,
        on_log: Callable[[str], None],
        on_work: Callable[[EtcWorkPackage], None],
        on_status: Callable[[str], None],
    ) -> None:
        self.config = config
        self.on_log = on_log
        self.on_work = on_work
        self.on_status = on_status

        self.session = EtcSession()

        self._sock: Optional[socket.socket] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._poll_thread: Optional[threading.Thread] = None
        self._hashrate_thread: Optional[threading.Thread] = None

        self._send_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._rpc_lock = threading.Lock()
        self._stop = threading.Event()

        self._rpc_id = 1
        self._pending: dict[int, queue.Queue[dict]] = {}

        self._recv_buffer = b""
        self._alive = False
        self._fatal_error: str = ""
        self._current_job_fingerprint = ""
        self._last_reported_hashrate_hs = 0.0
        self._worker_id = "0x" + (uuid.uuid4().hex + uuid.uuid4().hex)

    @property
    def alive(self) -> bool:
        return self._alive and not self._stop.is_set()

    @property
    def fatal_error(self) -> str:
        return self._fatal_error

    def set_hashrate(self, hps: float) -> None:
        with self._state_lock:
            self._last_reported_hashrate_hs = max(0.0, float(hps))

    def connect(self) -> None:
        self._stop.clear()
        self._recv_buffer = b""
        self._fatal_error = ""
        self._current_job_fingerprint = ""
        self._alive = False
        self.session.connected = False
        self.session.authorized = False
        self.on_status("connecting")

        raw = socket.create_connection(
            (self.config.host, int(self.config.port)),
            timeout=float(self.config.socket_timeout_s),
        )

        try:
            raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass

        if bool(self.config.use_tls):
            ctx = ssl.create_default_context()
            raw = ctx.wrap_socket(raw, server_hostname=self.config.host)

        self._configure_socket(raw)
        raw.settimeout(None)

        with self._state_lock:
            self._sock = raw
            self._alive = True
            self.session.connected = True

        self._reader_thread = threading.Thread(target=self._reader_loop, name="EtcPoolReader", daemon=True)
        self._reader_thread.start()

        self.on_log(f"[pool] connected host={self.config.host} port={self.config.port} tls={self.config.use_tls}")

        try:
            self._authorize()
            self._fetch_and_publish_work_once()
        except Exception:
            self.close()
            raise

        self._poll_thread = threading.Thread(target=self._poll_work_loop, name="EtcPoolPoll", daemon=True)
        self._poll_thread.start()

        self._hashrate_thread = threading.Thread(target=self._hashrate_loop, name="EtcHashrateReport", daemon=True)
        self._hashrate_thread.start()

    def _configure_socket(self, sock: socket.socket) -> None:
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        except Exception:
            return

        idle_s = max(5, int(float(getattr(self.config, "keepalive_idle_s", 60.0))))
        interval_s = max(1, int(float(getattr(self.config, "keepalive_interval_s", 15.0))))

        try:
            if hasattr(socket, "SIO_KEEPALIVE_VALS"):
                sock.ioctl(socket.SIO_KEEPALIVE_VALS, (1, idle_s * 1000, interval_s * 1000))
                self.on_log(
                    f"[pool] tcp keepalive enabled idle={idle_s}s interval={interval_s}s (windows)"
                )
                return
        except Exception:
            pass

        try:
            if hasattr(socket, "TCP_KEEPIDLE"):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, idle_s)
            if hasattr(socket, "TCP_KEEPINTVL"):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, interval_s)
            if hasattr(socket, "TCP_KEEPCNT"):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 4)
            self.on_log(
                f"[pool] tcp keepalive enabled idle={idle_s}s interval={interval_s}s"
            )
        except Exception:
            pass

    def _authorize(self) -> None:
        last_error = ""

        login = str(self.config.login or "").strip()
        password = str(self.config.password or "").strip()

        attempts: list[list[str]] = []
        if password:
            attempts.append([login, password])
        attempts.append([login])

        seen: set[tuple[str, ...]] = set()
        unique_attempts: list[list[str]] = []
        for params in attempts:
            key = tuple(params)
            if key in seen:
                continue
            seen.add(key)
            unique_attempts.append(params)

        for params in unique_attempts:
            try:
                resp = self._rpc("eth_submitLogin", params, timeout=float(self.config.rpc_timeout_s))
                if bool(resp.get("result")):
                    self.session.authorized = True
                    self.on_status("authorized")
                    self.on_log(f"[pool] authorized login={self.config.login}")
                    return
                last_error = str(resp.get("error") or resp)
            except Exception as exc:
                last_error = str(exc)

        raise RuntimeError(f"eth_submitLogin failed: {last_error or 'unknown error'}")

    def close(self) -> None:
        self._stop.set()
        self._mark_transport_dead("closed", emit_status=False, emit_log=False)

        current = threading.current_thread()
        for thread in (self._reader_thread, self._poll_thread, self._hashrate_thread):
            if thread is not None and thread is not current:
                try:
                    thread.join(timeout=2.0)
                except Exception:
                    pass

        self._reader_thread = None
        self._poll_thread = None
        self._hashrate_thread = None
        self.session.authorized = False
        self.session.connected = False
        self.on_status("closed")

    def submit(self, share: EtcCandidateShare, pow_hash_hex: str) -> SubmitResult:
        if self.config.dry_run_submissions:
            return SubmitResult(
                accepted=False,
                status="dry-run",
                error="submission disabled by config",
                raw=None,
            )

        try:
            resp = self._rpc(
                "eth_submitWork",
                [
                    nonce_hex_normalized(share.nonce_hex),
                    ensure_0x(pow_hash_hex),
                    mix_digest_normalized(share.mix_digest_hex),
                ],
                timeout=float(self.config.submit_timeout_s),
            )
            accepted = bool(resp.get("result"))
            err = resp.get("error")
            return SubmitResult(
                accepted=accepted,
                status="accepted" if accepted else "rejected",
                error="" if accepted else (str(err) if err else ""),
                raw=resp,
            )
        except Exception as exc:
            return SubmitResult(accepted=False, status="error", error=str(exc), raw=None)

    def _poll_work_loop(self) -> None:
        interval = max(0.10, float(self.config.work_poll_interval_s))
        while not self._stop.is_set():
            try:
                if not self.alive:
                    break
                self._fetch_and_publish_work_once()
            except Exception as exc:
                if self._stop.is_set():
                    break
                if not self.alive:
                    break
                self.on_log(f"[pool] work poll error: {exc}")

            if self._stop.wait(interval):
                break

    def _fetch_and_publish_work_once(self) -> None:
        resp = self._rpc("eth_getWork", [], timeout=float(self.config.rpc_timeout_s))
        if "error" in resp and resp["error"]:
            raise RuntimeError(str(resp["error"]))

        pkg = parse_eth_getwork_message(resp)
        fingerprint = (
            f"{pkg.pow_hash_hex}|{pkg.seed_hash_hex}|{pkg.target_hex}|"
            f"{pkg.block_height}|{pkg.algorithm}"
        )
        if fingerprint != self._current_job_fingerprint:
            self._current_job_fingerprint = fingerprint
            self.on_log(
                f"[pool] new_work job_id={pkg.job_id} epoch={pkg.epoch} "
                f"height={pkg.block_height} algo={pkg.algorithm} target={pkg.target_hex}"
            )
            self.on_work(pkg)

    def _hashrate_loop(self) -> None:
        interval = max(1.0, float(self.config.hashrate_report_interval_s))
        while not self._stop.is_set():
            try:
                if self.alive:
                    with self._state_lock:
                        hps = max(0.0, float(self._last_reported_hashrate_hs))
                    if hps > 0.0:
                        resp = self._rpc(
                            "eth_submitHashrate",
                            [hex(int(hps)), self._worker_id],
                            timeout=float(self.config.rpc_timeout_s),
                        )
                        ok = bool(resp.get("result"))
                        self.on_log(f"[pool] submitHashrate rate={int(hps)}H/s accepted={ok}")
            except Exception as exc:
                if self._stop.is_set():
                    break
                if not self.alive:
                    break
                self.on_log(f"[pool] hashrate report failed: {exc}")

            if self._stop.wait(interval):
                break

    def _rpc(self, method: str, params: list, timeout: float) -> dict:
        # Serialize RPC traffic on this socket. A lot of mining pool servers are happier
        # when the client does not pipeline requests aggressively.
        with self._rpc_lock:
            sock = self._sock
            if sock is None or not self.alive:
                raise RuntimeError(self._fatal_error or "socket is not connected")

            q: queue.Queue[dict] = queue.Queue(maxsize=1)
            with self._pending_lock:
                req_id = self._rpc_id
                self._rpc_id += 1
                self._pending[req_id] = q

            payload = {"id": req_id, "jsonrpc": "2.0", "method": method, "params": params}

            try:
                self._send_json(payload)
                try:
                    msg = q.get(timeout=max(0.1, float(timeout)))
                except queue.Empty as exc:
                    raise RuntimeError(f"{method} timed out after {float(timeout):.1f}s") from exc

                if not isinstance(msg, dict):
                    raise RuntimeError(f"invalid rpc response for {method}: {msg!r}")

                if msg.get("__transport_error__"):
                    raise RuntimeError(str(msg.get("error") or "transport error"))

                return msg
            finally:
                with self._pending_lock:
                    self._pending.pop(req_id, None)

    def _send_json(self, payload: dict) -> None:
        raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        sock = self._sock
        if sock is None:
            raise RuntimeError("socket is not connected")

        with self._send_lock:
            try:
                sock.sendall(raw)
            except Exception as exc:
                self._mark_transport_dead(str(exc), emit_status=True, emit_log=True)
                raise

    def _fail_pending(self, error_text: str) -> None:
        with self._pending_lock:
            queues = list(self._pending.values())
            self._pending.clear()

        marker = {"__transport_error__": True, "error": str(error_text or "connection closed")}
        for q in queues:
            try:
                q.put_nowait(marker)
            except Exception:
                pass

    def _mark_transport_dead(self, reason: str, emit_status: bool, emit_log: bool) -> None:
        with self._state_lock:
            sock = self._sock
            was_alive = self._alive or sock is not None
            self._sock = None
            self._alive = False
            self.session.connected = False
            if reason:
                self._fatal_error = str(reason)

        if sock is not None:
            try:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except Exception:
                    pass
                sock.close()
            except Exception:
                pass

        self._fail_pending(reason or "connection closed")

        if was_alive and not self._stop.is_set():
            if emit_log and reason:
                self.on_log(f"[pool] transport lost: {reason}")
            if emit_status:
                self.on_status("disconnected")

    def _reader_loop(self) -> None:
        while not self._stop.is_set():
            try:
                sock = self._sock
                if sock is None:
                    break

                chunk = sock.recv(4096)
                if not chunk:
                    self._mark_transport_dead("remote closed connection", emit_status=True, emit_log=True)
                    break

                self._recv_buffer += chunk
                while b"\n" in self._recv_buffer:
                    line, self._recv_buffer = self._recv_buffer.split(b"\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line.decode("utf-8"))
                    except Exception as exc:
                        self.on_log(f"[pool] invalid json line ignored: {exc} raw={line!r}")
                        continue
                    self._handle_message(msg)
            except Exception as exc:
                self._mark_transport_dead(str(exc), emit_status=True, emit_log=True)
                break

    def _try_handle_pushed_work(self, msg: dict) -> bool:
        try:
            raw_id = msg.get("id")
            if raw_id not in (None, 0, "0"):
                return False

            result = msg.get("result")
            if not isinstance(result, (list, tuple)) or len(result) < 3:
                return False

            pkg = parse_eth_getwork_message(msg)
            fingerprint = (
                f"{pkg.pow_hash_hex}|{pkg.seed_hash_hex}|{pkg.target_hex}|"
                f"{pkg.block_height}|{pkg.algorithm}"
            )
            if fingerprint != self._current_job_fingerprint:
                self._current_job_fingerprint = fingerprint
                self.on_log(
                    f"[pool] new_work job_id={pkg.job_id} epoch={pkg.epoch} "
                    f"height={pkg.block_height} algo={pkg.algorithm} target={pkg.target_hex}"
                )
                self.on_work(pkg)
            return True
        except Exception as exc:
            self.on_log(f"[pool] pushed work parse failed: {exc}")
            return False

    def _handle_message(self, msg: dict) -> None:
        if self._try_handle_pushed_work(msg):
            return

        msg_id = msg.get("id")
        if msg_id is None:
            method = msg.get("method")
            if method:
                self.on_log(f"[pool] notification method={method} msg={msg!r}")
            else:
                self.on_log(f"[pool] notification msg={msg!r}")
            return

        try:
            msg_id_int = int(msg_id)
        except Exception:
            self.on_log(f"[pool] ignoring response with non-integer id: {msg!r}")
            return

        with self._pending_lock:
            q = self._pending.get(msg_id_int)

        if q is not None:
            try:
                q.put_nowait(msg)
            except queue.Full:
                pass
        else:
            self.on_log(f"[pool] late/unmatched response id={msg_id_int} msg={msg!r}")