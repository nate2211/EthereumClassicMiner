from __future__ import annotations

from etc_models import EtcPreparedWork, EtcWorkPackage


ETCHASH_ACTIVATION_BLOCK = 11_700_000
OLD_EPOCH_LENGTH = 30_000
NEW_EPOCH_LENGTH = 60_000


def clean_hex(text: str) -> str:
    raw = (text or "").strip().lower()
    if raw.startswith("0x"):
        raw = raw[2:]
    return "".join(ch for ch in raw if ch in "0123456789abcdef")


def ensure_0x(text: str) -> str:
    return "0x" + clean_hex(text)


def hex_to_bytes(text: str) -> bytes:
    raw = clean_hex(text)
    if len(raw) % 2 != 0:
        raw = "0" + raw
    return bytes.fromhex(raw)


def bytes_to_hex0x(data: bytes) -> str:
    return "0x" + bytes(data).hex()


def target_hex_to_int(target_hex: str) -> int:
    raw = clean_hex(target_hex)
    if not raw:
        return 0
    return int(raw, 16)


def target_int_to_bytes_be(value: int) -> bytes:
    ivalue = int(value)
    if ivalue < 0:
        raise ValueError("target must be non-negative")
    if ivalue > ((1 << 256) - 1):
        raise ValueError("target does not fit into 32 bytes")
    return ivalue.to_bytes(32, "big", signed=False)


def target_hex_to_bytes_be(target_hex: str) -> bytes:
    return target_int_to_bytes_be(target_hex_to_int(target_hex))


def hash_meets_target_be(hash32_be: bytes, target_int: int) -> bool:
    if len(hash32_be) != 32:
        return False
    return int.from_bytes(hash32_be, "big", signed=False) <= int(target_int)


def _keccak_256(data: bytes) -> bytes:
    try:
        import sha3  # type: ignore
        k = sha3.keccak_256()
        k.update(data)
        return k.digest()
    except Exception:
        pass

    try:
        from Crypto.Hash import keccak  # type: ignore
        k = keccak.new(digest_bits=256)
        k.update(data)
        return k.digest()
    except Exception:
        pass

    try:
        from eth_hash.auto import keccak as eth_keccak  # type: ignore
        return bytes(eth_keccak(data))
    except Exception:
        pass

    raise RuntimeError(
        "No Keccak-256 backend available. Install one of: pysha3, pycryptodome, or eth-hash."
    )


def seed_hash_to_epoch(seed_hash_hex: str, max_epochs: int = 100000) -> int:
    target = hex_to_bytes(seed_hash_hex)
    if len(target) != 32:
        raise ValueError("seed_hash_hex must decode to exactly 32 bytes")

    seed = b"\x00" * 32
    if seed == target:
        return 0

    for epoch in range(1, int(max_epochs) + 1):
        seed = _keccak_256(seed)
        if seed == target:
            return epoch

    raise ValueError(
        f"Could not resolve epoch from seed hash within {max_epochs} epochs: {ensure_0x(seed_hash_hex)}"
    )


def etchash_epoch_from_height(height: int, activation_block: int = ETCHASH_ACTIVATION_BLOCK) -> int:
    h = max(0, int(height))
    if h >= int(activation_block):
        return h // NEW_EPOCH_LENGTH
    return h // OLD_EPOCH_LENGTH


def normalize_32byte_hex(text: str, field_name: str) -> str:
    raw = clean_hex(text)
    if len(raw) != 64:
        raise ValueError(
            f"{field_name} must be exactly 32 bytes (64 hex chars), got {len(raw)} hex chars"
        )
    return "0x" + raw


def normalize_target_hex(text: str) -> str:
    raw = clean_hex(text)
    if not raw:
        raise ValueError("target_hex is empty")
    if len(raw) > 64:
        raise ValueError("target_hex exceeds 32 bytes")
    return "0x" + raw.rjust(64, "0")


def nonce_hex_normalized(text: str) -> str:
    raw = clean_hex(text)
    if len(raw) > 16:
        raise ValueError("nonce_hex exceeds 8 bytes")
    return "0x" + raw.rjust(16, "0")


def mix_digest_normalized(text: str) -> str:
    raw = clean_hex(text)
    if len(raw) != 64:
        raise ValueError(
            f"mix_digest_hex must be exactly 32 bytes (64 hex chars), got {len(raw)} hex chars"
        )
    return "0x" + raw


def _parse_intish(value) -> int:
    if value is None:
        return 0
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not text:
        return 0
    if text.lower().startswith("0x"):
        return int(text, 16)
    return int(text)


def build_job_id(
    pow_hash_hex: str,
    seed_hash_hex: str,
    target_hex: str,
    block_height: int = 0,
    algorithm: str = "etchash",
) -> str:
    return (
        f"{clean_hex(pow_hash_hex)[:16]}:"
        f"{clean_hex(seed_hash_hex)[:16]}:"
        f"{clean_hex(target_hex)[:16]}:"
        f"{int(block_height)}:"
        f"{str(algorithm or 'etchash').strip().lower()}"
    )


def work_identity_from_pkg(work: EtcWorkPackage) -> str:
    return "|".join(
        [
            str(work.job_id or "").strip(),
            str(work.pow_hash_hex or "").strip().lower(),
            str(work.seed_hash_hex or "").strip().lower(),
            str(work.target_hex or "").strip().lower(),
            str(int(work.epoch)),
            str(int(getattr(work, "block_height", 0) or 0)),
            str(getattr(work, "algorithm", "etchash") or "etchash").strip().lower(),
        ]
    )


def parse_eth_getwork_message(message) -> EtcWorkPackage:
    if isinstance(message, dict):
        result = message.get("result")
        algo = str(message.get("algo") or "etchash").strip().lower() or "etchash"
    else:
        result = message
        algo = "etchash"

    if not isinstance(result, (list, tuple)) or len(result) < 3:
        raise ValueError(f"eth_getWork returned unexpected result: {message!r}")

    pow_hash_hex = normalize_32byte_hex(str(result[0]), "pow_hash_hex")
    seed_hash_hex = normalize_32byte_hex(str(result[1]), "seed_hash_hex")
    target_hex = normalize_target_hex(str(result[2]))

    block_height = 0
    if len(result) >= 4:
        try:
            block_height = _parse_intish(result[3])
        except Exception:
            block_height = 0

    if algo == "etchash" and block_height > 0:
        epoch = etchash_epoch_from_height(block_height)
    else:
        epoch = seed_hash_to_epoch(seed_hash_hex)

    target_int = target_hex_to_int(target_hex)
    job_id = build_job_id(pow_hash_hex, seed_hash_hex, target_hex, block_height, algo)

    return EtcWorkPackage(
        job_id=job_id,
        pow_hash_hex=pow_hash_hex,
        seed_hash_hex=seed_hash_hex,
        target_hex=target_hex,
        target_int=target_int,
        epoch=epoch,
        block_height=block_height,
        algorithm=algo,
    )


def prepare_work(work: EtcWorkPackage) -> EtcPreparedWork:
    pow_hash_hex = normalize_32byte_hex(work.pow_hash_hex, "pow_hash_hex")
    seed_hash_hex = normalize_32byte_hex(work.seed_hash_hex, "seed_hash_hex")
    target_hex = normalize_target_hex(work.target_hex)

    pow_hash32 = hex_to_bytes(pow_hash_hex)
    seed_hash32 = hex_to_bytes(seed_hash_hex)
    target_int = target_hex_to_int(target_hex)
    target32_be = target_int_to_bytes_be(target_int)

    if len(pow_hash32) != 32:
        raise ValueError("pow_hash_hex must decode to exactly 32 bytes")
    if len(seed_hash32) != 32:
        raise ValueError("seed_hash_hex must decode to exactly 32 bytes")
    if len(target32_be) != 32:
        raise ValueError("target_hex must decode to exactly 32 bytes")
    if target_int <= 0:
        raise ValueError("target_hex produced a non-positive target")

    algo = str(work.algorithm or "etchash").strip().lower() or "etchash"
    block_height = int(getattr(work, "block_height", 0) or 0)

    epoch = int(work.epoch)
    if algo == "etchash" and block_height > 0:
        epoch = etchash_epoch_from_height(block_height)
    elif epoch < 0:
        raise ValueError("epoch must be >= 0")
    elif epoch == 0:
        epoch = seed_hash_to_epoch(seed_hash_hex)

    job_id = str(work.job_id or "").strip() or build_job_id(
        pow_hash_hex,
        seed_hash_hex,
        target_hex,
        block_height,
        algo,
    )

    return EtcPreparedWork(
        job_id=job_id,
        pow_hash_hex=pow_hash_hex,
        seed_hash_hex=seed_hash_hex,
        target_hex=target_hex,
        pow_hash32=pow_hash32,
        seed_hash32=seed_hash32,
        target32_be=target32_be,
        target_int=target_int,
        epoch=epoch,
        block_height=block_height,
        algorithm=algo,
    )