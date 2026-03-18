from __future__ import annotations

from etc_models import EtcMinerConfig
from etc_worker import EthereumClassicMinerWorker


def main() -> None:
    cfg = EtcMinerConfig(
        host="etc.2miners.com",
        port=1010,
        login="0x66b8a0B40541FC4bE2B0D5ba4020DeDc4D326AF4.worker",
        password="x",
        use_tls=False,
        scan_backend="auto",
        allow_backend_fallbacks=True,
        strict_real_hashing=True,
        dry_run_submissions=False,
        native_dll_path="EthereumClassicProject.dll",
        kernel_path="etc_hashimoto_scan.cl",
        opencl_loader="OpenCL.dll",
        platform_index=0,
        device_index=0,
        local_work_size=128,
        opencl_scan_window_nonces=262_144,
        native_scan_window_nonces=65_536,
        python_scan_window_nonces=2_048,
        max_results_per_scan=16,
        work_poll_interval_s=1.0,
        hashrate_report_interval_s=30.0,
    )

    worker = EthereumClassicMinerWorker(cfg)
    worker.run()


if __name__ == "__main__":
    main()