from __future__ import annotations

import json
import os
import re
import sys
import threading
from collections import deque
from dataclasses import asdict
from typing import Optional

from PyQt5.QtCore import QThread, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QCloseEvent, QFont, QTextCursor
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from etc_models import EtcMinerConfig
from etc_opencl_scanner import OpenCLEtchashScanner
from etc_worker import EthereumClassicMinerWorker


MAX_LOG_LINES = 20000
MAX_PENDING_THREAD_LOGS = 5000
LOG_POLL_INTERVAL_MS = 100
MAX_LOGS_PER_POLL = 1000


def _base_dir() -> str:
    return os.path.abspath(os.path.dirname(__file__))


def _config_path() -> str:
    return os.path.join(_base_dir(), "etc_gui_config.json")


def _logs_dir() -> str:
    path = os.path.join(_base_dir(), "logs")
    os.makedirs(path, exist_ok=True)
    return path


class StatCard(QFrame):
    def __init__(self, title: str, value: str = "-", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("StatCard")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(5)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("CardTitle")

        self.value_label = QLabel(value)
        self.value_label.setObjectName("CardValue")
        self.value_label.setTextInteractionFlags(Qt.TextSelectableByMouse)

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)

    def set_value(self, text: str) -> None:
        self.value_label.setText(text)


class MinerThread(QThread):
    status_signal = pyqtSignal(str)
    finished_signal = pyqtSignal()

    def __init__(self, config: EtcMinerConfig) -> None:
        super().__init__()
        self.config = config
        self.worker: Optional[EthereumClassicMinerWorker] = None

        self._log_lock = threading.Lock()
        self._log_buffer: deque[str] = deque()
        self._dropped_log_count = 0

    def run(self) -> None:
        try:
            self.worker = EthereumClassicMinerWorker(
                self.config,
                on_log=self._buffer_log,
                on_status=self.status_signal.emit,
            )
            self.worker.run()
        except Exception as exc:
            self._buffer_log(f"[gui] worker crashed: {exc}")
            self.status_signal.emit("error")
        finally:
            self.finished_signal.emit()

    def request_stop(self) -> None:
        if self.worker is not None:
            try:
                self.worker.stop()
            except Exception as exc:
                self._buffer_log(f"[gui] stop error: {exc}")

    def _buffer_log(self, line: str) -> None:
        text = str(line)
        with self._log_lock:
            if len(self._log_buffer) >= MAX_PENDING_THREAD_LOGS:
                self._dropped_log_count += 1
                return
            self._log_buffer.append(text)

    def drain_logs(self, max_items: int = MAX_LOGS_PER_POLL) -> list[str]:
        out: list[str] = []
        with self._log_lock:
            if self._dropped_log_count > 0:
                out.append(f"[gui] dropped {self._dropped_log_count} queued log lines")
                self._dropped_log_count = 0

            count = 0
            while self._log_buffer and count < max_items:
                out.append(self._log_buffer.popleft())
                count += 1
        return out


class EthereumClassicMinerWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()

        self.thread: Optional[MinerThread] = None
        self.log_lines: list[str] = []

        self.accepted_count = 0
        self.rejected_count = 0
        self.last_job_id = "-"
        self.last_nonce = "-"
        self.last_epoch = "-"
        self.last_hashrate = "-"
        self.current_status = "idle"
        self.current_scanner = "-"

        self.setWindowTitle("Ethereum Classic Miner Control Panel")
        self.resize(1660, 1020)
        self.setMinimumSize(1280, 760)

        self._build_ui()
        self._apply_dark_theme()
        self._load_config()
        self._refresh_devices(initial=True)
        self._sync_button_state(running=False)
        self._sync_backend_ui()

        self._log_poll_timer = QTimer(self)
        self._log_poll_timer.setInterval(LOG_POLL_INTERVAL_MS)
        self._log_poll_timer.timeout.connect(self._poll_worker_logs)
        self._log_poll_timer.start()

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)

        outer = QVBoxLayout(root)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        outer.addWidget(self._build_header(), 0)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        self.left_scroll = self._build_left_panel()
        self.right_tabs = self._build_right_panel()

        splitter.addWidget(self.left_scroll)
        splitter.addWidget(self.right_tabs)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([500, 1160])

        outer.addWidget(splitter, 1)

    def _build_header(self) -> QWidget:
        frame = QFrame()
        frame.setObjectName("HeaderFrame")

        layout = QHBoxLayout(frame)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)

        title = QLabel("Ethereum Classic Miner Control Panel")
        title.setObjectName("AppTitle")

        subtitle = QLabel("Backend-aware ETC GUI for OpenCL, native, and python scan modes.")
        subtitle.setObjectName("AppSubtitle")

        title_col.addWidget(title)
        title_col.addWidget(subtitle)

        layout.addLayout(title_col, 1)

        self.header_status_label = QLabel("IDLE")
        self.header_status_label.setObjectName("StatusBadge")
        self.header_status_label.setAlignment(Qt.AlignCenter)
        self.header_status_label.setMinimumWidth(120)

        layout.addWidget(self.header_status_label, 0, Qt.AlignRight | Qt.AlignVCenter)
        return frame

    def _build_left_panel(self) -> QWidget:
        container = QWidget()
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(10)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setObjectName("SettingsScrollArea")

        content = QWidget()
        content.setObjectName("SettingsPane")

        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        layout.addWidget(self._build_status_group())
        layout.addWidget(self._build_pool_group())
        layout.addWidget(self._build_backend_group())
        layout.addWidget(self._build_opencl_group())
        layout.addWidget(self._build_runtime_group())
        layout.addStretch(1)

        scroll.setWidget(content)

        outer.addWidget(scroll, 1)
        outer.addWidget(self._build_bottom_button_bar(), 0)

        return container

    def _build_right_panel(self) -> QTabWidget:
        tabs = QTabWidget()
        tabs.setObjectName("MainTabs")
        tabs.addTab(self._build_log_tab(), "Live Log")
        tabs.addTab(self._build_overview_tab(), "Overview")
        return tabs

    def _build_status_group(self) -> QWidget:
        group = QGroupBox("Session")
        layout = QVBoxLayout(group)
        layout.setSpacing(10)

        row1 = QHBoxLayout()
        row1.setSpacing(8)

        self.side_status_value = QLabel("idle")
        self.side_status_value.setObjectName("InlineValue")

        self.side_scanner_value = QLabel("-")
        self.side_scanner_value.setObjectName("InlineValue")

        row1.addWidget(QLabel("Status:"))
        row1.addWidget(self.side_status_value, 1)
        row1.addWidget(QLabel("Scanner:"))
        row1.addWidget(self.side_scanner_value, 1)

        row2 = QHBoxLayout()
        row2.setSpacing(8)

        self.side_epoch_value = QLabel("-")
        self.side_epoch_value.setObjectName("InlineValue")

        self.side_hashrate_value = QLabel("-")
        self.side_hashrate_value.setObjectName("InlineValue")

        row2.addWidget(QLabel("Epoch:"))
        row2.addWidget(self.side_epoch_value, 1)
        row2.addWidget(QLabel("Hashrate:"))
        row2.addWidget(self.side_hashrate_value, 1)

        layout.addLayout(row1)
        layout.addLayout(row2)
        return group

    def _build_bottom_button_bar(self) -> QWidget:
        frame = QFrame()
        frame.setObjectName("BottomBar")

        layout = QHBoxLayout(frame)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)

        self.start_button = QPushButton("Start")
        self.start_button.setObjectName("PrimaryButton")

        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("DangerButton")

        self.save_cfg_button = QPushButton("Save Config")
        self.save_log_button = QPushButton("Save Log")
        self.clear_log_button = QPushButton("Clear Log")

        self.start_button.clicked.connect(self._start_miner)
        self.stop_button.clicked.connect(self._stop_miner)
        self.save_cfg_button.clicked.connect(self._save_config)
        self.save_log_button.clicked.connect(self._save_log)
        self.clear_log_button.clicked.connect(self._clear_log)

        layout.addWidget(self.start_button)
        layout.addWidget(self.stop_button)
        layout.addStretch(1)
        layout.addWidget(self.save_cfg_button)
        layout.addWidget(self.save_log_button)
        layout.addWidget(self.clear_log_button)

        return frame

    def _build_pool_group(self) -> QWidget:
        group = QGroupBox("Pool / JSON-RPC")
        form = QFormLayout(group)
        form.setLabelAlignment(Qt.AlignRight)
        form.setFormAlignment(Qt.AlignTop)
        form.setSpacing(10)

        self.host_edit = QLineEdit()
        self.port_spin = QSpinBox()
        self.port_spin.setRange(1, 65535)

        self.login_edit = QLineEdit()
        self.password_edit = QLineEdit()
        self.agent_edit = QLineEdit()
        self.use_tls_check = QCheckBox("Use TLS")

        self.login_edit.setPlaceholderText("0xYourEtcWallet.worker")
        self.password_edit.setPlaceholderText("x")
        self.agent_edit.setPlaceholderText("OpenCL-ETC/1.0")

        form.addRow("Host:", self.host_edit)
        form.addRow("Port:", self.port_spin)
        form.addRow("Login:", self.login_edit)
        form.addRow("Password:", self.password_edit)
        form.addRow("Agent:", self.agent_edit)
        form.addRow("", self.use_tls_check)

        return group

    def _build_backend_group(self) -> QWidget:
        group = QGroupBox("Backend / Native")
        form = QFormLayout(group)
        form.setLabelAlignment(Qt.AlignRight)
        form.setSpacing(10)

        self.scan_backend_combo = QComboBox()
        self.scan_backend_combo.addItems(["opencl", "native", "python", "auto"])
        self.scan_backend_combo.currentTextChanged.connect(self._sync_backend_ui)

        self.allow_fallbacks_check = QCheckBox("Allow backend fallbacks")
        self.strict_real_hashing_check = QCheckBox("Strict real hashing only")
        self.dry_run_submissions_check = QCheckBox("Dry-run submissions")
        self.strict_real_hashing_check.setChecked(True)

        self.native_dll_edit = QLineEdit()
        dll_row = QHBoxLayout()
        dll_row.setSpacing(6)
        dll_row.addWidget(self.native_dll_edit, 1)

        dll_browse = QPushButton("Browse")
        dll_browse.clicked.connect(self._browse_native_dll)
        dll_row.addWidget(dll_browse)

        form.addRow("Scan backend:", self.scan_backend_combo)
        form.addRow("Native DLL:", self._wrap_layout(dll_row))
        form.addRow("", self.allow_fallbacks_check)
        form.addRow("", self.strict_real_hashing_check)
        form.addRow("", self.dry_run_submissions_check)
        return group

    def _build_opencl_group(self) -> QWidget:
        group = QGroupBox("OpenCL")
        form = QFormLayout(group)
        form.setLabelAlignment(Qt.AlignRight)
        form.setSpacing(10)

        self.opencl_loader_edit = QLineEdit()
        self.kernel_path_edit = QLineEdit()
        self.build_options_edit = QLineEdit()

        kernel_row = QHBoxLayout()
        kernel_row.setSpacing(6)
        kernel_row.addWidget(self.kernel_path_edit, 1)

        kernel_browse = QPushButton("Browse")
        kernel_browse.clicked.connect(self._browse_kernel)
        kernel_row.addWidget(kernel_browse)

        self.platform_spin = QSpinBox()
        self.platform_spin.setRange(0, 999)

        self.device_spin = QSpinBox()
        self.device_spin.setRange(0, 999)

        self.local_work_size_spin = QSpinBox()
        self.local_work_size_spin.setRange(0, 4096)
        self.local_work_size_spin.setSpecialValueText("auto")

        self.device_combo = QComboBox()
        self.refresh_devices_button = QPushButton("Refresh Devices")
        self.refresh_devices_button.clicked.connect(self._refresh_devices)
        self.device_combo.currentIndexChanged.connect(self._device_selected)

        self.opencl_require_full_dag_check = QCheckBox("Require full DAG mode")
        self.opencl_verify_candidates_check = QCheckBox("Verify GPU candidates with native hash_full")
        self.opencl_require_full_dag_check.setChecked(True)
        self.opencl_verify_candidates_check.setChecked(True)

        device_box = QVBoxLayout()
        device_top = QHBoxLayout()
        device_top.setSpacing(6)
        device_top.addWidget(self.device_combo, 1)
        device_top.addWidget(self.refresh_devices_button)
        device_box.addLayout(device_top)

        form.addRow("OpenCL loader:", self.opencl_loader_edit)
        form.addRow("Kernel path:", self._wrap_layout(kernel_row))
        form.addRow("Build options:", self.build_options_edit)
        form.addRow("Detected device:", self._wrap_layout(device_box))
        form.addRow("Platform index:", self.platform_spin)
        form.addRow("Device index:", self.device_spin)
        form.addRow("Local work size:", self.local_work_size_spin)
        form.addRow("", self.opencl_require_full_dag_check)
        form.addRow("", self.opencl_verify_candidates_check)

        return group

    def _build_runtime_group(self) -> QWidget:
        group = QGroupBox("Runtime")
        form = QFormLayout(group)
        form.setLabelAlignment(Qt.AlignRight)
        form.setSpacing(10)

        self.opencl_scan_window_spin = QSpinBox()
        self.opencl_scan_window_spin.setRange(1, 2_000_000_000)

        self.native_scan_window_spin = QSpinBox()
        self.native_scan_window_spin.setRange(1, 2_000_000_000)

        self.python_scan_window_spin = QSpinBox()
        self.python_scan_window_spin.setRange(1, 2_000_000_000)

        self.max_results_spin = QSpinBox()
        self.max_results_spin.setRange(1, 4096)

        self.socket_timeout_spin = QDoubleSpinBox()
        self.socket_timeout_spin.setDecimals(2)
        self.socket_timeout_spin.setRange(0.10, 600.0)

        self.rpc_timeout_spin = QDoubleSpinBox()
        self.rpc_timeout_spin.setDecimals(2)
        self.rpc_timeout_spin.setRange(0.10, 600.0)

        self.submit_timeout_spin = QDoubleSpinBox()
        self.submit_timeout_spin.setDecimals(2)
        self.submit_timeout_spin.setRange(0.10, 600.0)

        self.work_poll_interval_spin = QDoubleSpinBox()
        self.work_poll_interval_spin.setDecimals(2)
        self.work_poll_interval_spin.setRange(0.05, 60.0)

        self.hashrate_report_interval_spin = QDoubleSpinBox()
        self.hashrate_report_interval_spin.setDecimals(2)
        self.hashrate_report_interval_spin.setRange(1.0, 600.0)

        self.idle_sleep_ms_spin = QSpinBox()
        self.idle_sleep_ms_spin.setRange(1, 5000)

        form.addRow("OpenCL scan window:", self.opencl_scan_window_spin)
        form.addRow("Native scan window:", self.native_scan_window_spin)
        form.addRow("Python scan window:", self.python_scan_window_spin)
        form.addRow("Max results / scan:", self.max_results_spin)
        form.addRow("Socket timeout (s):", self.socket_timeout_spin)
        form.addRow("RPC timeout (s):", self.rpc_timeout_spin)
        form.addRow("Submit timeout (s):", self.submit_timeout_spin)
        form.addRow("Work poll interval (s):", self.work_poll_interval_spin)
        form.addRow("Hashrate report (s):", self.hashrate_report_interval_spin)
        form.addRow("Idle sleep (ms):", self.idle_sleep_ms_spin)

        return group

    def _build_log_tab(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("Panel")

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)

        title = QLabel("Live Logs")
        title.setObjectName("SectionTitle")

        self.autoscroll_check = QCheckBox("Auto-scroll")
        self.autoscroll_check.setChecked(True)

        self.log_filter_edit = QLineEdit()
        self.log_filter_edit.setPlaceholderText("Filter log text...")
        self.log_filter_edit.textChanged.connect(self._rebuild_log_view)

        toolbar.addWidget(title)
        toolbar.addStretch(1)
        toolbar.addWidget(self.autoscroll_check)
        toolbar.addWidget(self.log_filter_edit, 1)

        self.log_edit = QPlainTextEdit()
        self.log_edit.setReadOnly(True)
        self.log_edit.setLineWrapMode(QPlainTextEdit.NoWrap)

        mono = QFont("Consolas")
        mono.setStyleHint(QFont.Monospace)
        mono.setPointSize(10)
        self.log_edit.setFont(mono)

        layout.addLayout(toolbar)
        layout.addWidget(self.log_edit, 1)

        return panel

    def _build_overview_tab(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("Panel")

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        title = QLabel("Overview")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)

        grid = QGridLayout()
        grid.setSpacing(10)

        self.status_card = StatCard("Status", "idle")
        self.backend_card = StatCard("Scanner", "-")
        self.job_card = StatCard("Job ID", "-")
        self.epoch_card = StatCard("Epoch", "-")
        self.hashrate_card = StatCard("Hashrate", "-")
        self.accepted_card = StatCard("Accepted", "0")
        self.rejected_card = StatCard("Rejected", "0")
        self.nonce_card = StatCard("Last Nonce", "-")

        grid.addWidget(self.status_card, 0, 0)
        grid.addWidget(self.backend_card, 0, 1)
        grid.addWidget(self.job_card, 0, 2)
        grid.addWidget(self.epoch_card, 0, 3)
        grid.addWidget(self.hashrate_card, 1, 0)
        grid.addWidget(self.accepted_card, 1, 1)
        grid.addWidget(self.rejected_card, 1, 2)
        grid.addWidget(self.nonce_card, 1, 3)

        layout.addLayout(grid)
        layout.addStretch(1)
        return panel

    @staticmethod
    def _wrap_layout(layout) -> QWidget:
        widget = QWidget()
        widget.setLayout(layout)
        return widget

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet(
            """
            QWidget {
                background-color: #11161d;
                color: #e8edf4;
                font-size: 10.5pt;
            }
            QMainWindow {
                background-color: #11161d;
            }
            QFrame#HeaderFrame, QFrame#Panel, QFrame#StatCard, QFrame#BottomBar {
                background-color: #181f28;
                border: 1px solid #273241;
                border-radius: 10px;
            }
            QGroupBox {
                background-color: #181f28;
                border: 1px solid #273241;
                border-radius: 10px;
                margin-top: 14px;
                padding-top: 12px;
                font-weight: 600;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 6px;
                color: #9bc2ff;
            }
            QLabel#AppTitle {
                font-size: 18pt;
                font-weight: 700;
                color: #ffffff;
            }
            QLabel#AppSubtitle {
                color: #aab6c5;
                font-size: 10pt;
            }
            QLabel#SectionTitle {
                font-size: 12pt;
                font-weight: 600;
                color: #ffffff;
            }
            QLabel#CardTitle {
                color: #9fb2c9;
                font-size: 9pt;
                font-weight: 600;
            }
            QLabel#CardValue {
                color: #ffffff;
                font-size: 15pt;
                font-weight: 700;
            }
            QLabel#InlineValue {
                color: #ffffff;
                font-weight: 600;
            }
            QLabel#StatusBadge {
                background-color: #1d2a36;
                border: 1px solid #35516d;
                border-radius: 16px;
                padding: 8px 14px;
                color: #eaf3ff;
                font-weight: 700;
                letter-spacing: 0.5px;
            }
            QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
                background-color: #0f141a;
                color: #f4f7fb;
                border: 1px solid #334355;
                border-radius: 7px;
                padding: 7px 9px;
                selection-background-color: #2b5ea7;
                selection-color: #ffffff;
            }
            QPlainTextEdit {
                font-size: 10pt;
            }
            QComboBox QAbstractItemView {
                background-color: #131920;
                color: #f4f7fb;
                border: 1px solid #334355;
                selection-background-color: #2b5ea7;
            }
            QPushButton {
                background-color: #233447;
                color: #f5f8fc;
                border: 1px solid #31475e;
                border-radius: 6px;
                padding: 5px 10px;
                min-height: 24px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #2d435a;
            }
            QPushButton:disabled {
                background-color: #202a35;
                color: #7f92a5;
                border: 1px solid #2a3948;
            }
            QPushButton#PrimaryButton {
                background-color: #1f4f8c;
                border: 1px solid #2f68b2;
            }
            QPushButton#PrimaryButton:hover {
                background-color: #2964ad;
            }
            QPushButton#DangerButton {
                background-color: #7f2f3a;
                border: 1px solid #a24451;
            }
            QPushButton#DangerButton:hover {
                background-color: #97414d;
            }
            QCheckBox {
                spacing: 8px;
            }
            QSplitter::handle {
                background-color: #24303d;
            }
            QScrollArea {
                border: none;
                background: transparent;
            }
            QScrollBar:vertical {
                background: #121821;
                width: 12px;
                margin: 2px;
                border-radius: 6px;
            }
            QScrollBar::handle:vertical {
                background: #3a4a5d;
                min-height: 30px;
                border-radius: 6px;
            }
            QScrollBar::handle:vertical:hover {
                background: #50657e;
            }
            QScrollBar::add-line:vertical,
            QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QTabWidget::pane {
                border: 1px solid #273241;
                background: #181f28;
                border-radius: 10px;
                top: -1px;
            }
            QTabBar::tab {
                background: #141b23;
                color: #cfd9e6;
                padding: 10px 18px;
                margin-right: 4px;
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
                min-width: 120px;
            }
            QTabBar::tab:selected {
                background: #1f4f8c;
                color: #ffffff;
            }
            QTabBar::tab:hover:!selected {
                background: #223041;
            }
            """
        )

    def _default_config(self) -> EtcMinerConfig:
        return EtcMinerConfig(
            host="etc.2miners.com",
            port=1010,
            login="0xYourEtcWallet.worker",
            password="x",
            agent="OpenCL-ETC/1.0",
            use_tls=False,
            scan_backend="auto",
            allow_backend_fallbacks=True,
            strict_real_hashing=True,
            dry_run_submissions=False,
            native_dll_path=os.path.join(_base_dir(), "EthereumClassicProject.dll"),
            opencl_loader=os.path.join(_base_dir(), "OpenCL.dll"),
            kernel_path=os.path.join(_base_dir(), "etc_hashimoto_scan.cl"),
            build_options="-cl-std=CL1.2",
            platform_index=0,
            device_index=0,
            local_work_size=128,
            opencl_require_full_dag=True,
            opencl_verify_candidates=True,
            opencl_scan_window_nonces=262_144,
            native_scan_window_nonces=65_536,
            python_scan_window_nonces=2_048,
            max_results_per_scan=16,
            idle_sleep_s=0.02,
            socket_timeout_s=30.0,
            rpc_timeout_s=15.0,
            submit_timeout_s=15.0,
            work_poll_interval_s=1.0,
            hashrate_report_interval_s=30.0,
        )

    def _load_config(self) -> None:
        cfg = self._default_config()
        path = _config_path()

        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as file:
                    raw = json.load(file)
                cfg = EtcMinerConfig.from_mapping(raw)
            except Exception as exc:
                self._append_log_direct(f"[gui] failed to load config, using defaults: {exc}")

        self._apply_config(cfg)

    def _save_config(self) -> None:
        try:
            cfg = self._collect_config()
            with open(_config_path(), "w", encoding="utf-8") as file:
                json.dump(asdict(cfg), file, indent=2)
            self._append_log_direct(f"[gui] config saved to {_config_path()}")
        except Exception as exc:
            QMessageBox.critical(self, "Save Config Failed", str(exc))

    def _apply_config(self, cfg: EtcMinerConfig) -> None:
        self.host_edit.setText(cfg.host)
        self.port_spin.setValue(int(cfg.port))
        self.login_edit.setText(cfg.login)
        self.password_edit.setText(cfg.password)
        self.agent_edit.setText(cfg.agent)
        self.use_tls_check.setChecked(bool(cfg.use_tls))

        self.scan_backend_combo.setCurrentText(cfg.normalized_scan_backend())
        self.allow_fallbacks_check.setChecked(bool(cfg.allow_backend_fallbacks))
        self.strict_real_hashing_check.setChecked(bool(cfg.strict_real_hashing))
        self.dry_run_submissions_check.setChecked(bool(cfg.dry_run_submissions))
        self.native_dll_edit.setText(cfg.native_dll_path)

        self.opencl_loader_edit.setText(cfg.opencl_loader)
        self.kernel_path_edit.setText(cfg.kernel_path)
        self.build_options_edit.setText(cfg.build_options)
        self.platform_spin.setValue(int(cfg.platform_index))
        self.device_spin.setValue(int(cfg.device_index))
        self.local_work_size_spin.setValue(int(cfg.local_work_size or 0))
        self.opencl_require_full_dag_check.setChecked(bool(cfg.opencl_require_full_dag))
        self.opencl_verify_candidates_check.setChecked(bool(cfg.opencl_verify_candidates))

        self.opencl_scan_window_spin.setValue(int(cfg.opencl_scan_window_nonces))
        self.native_scan_window_spin.setValue(int(cfg.native_scan_window_nonces))
        self.python_scan_window_spin.setValue(int(cfg.python_scan_window_nonces))
        self.max_results_spin.setValue(int(cfg.max_results_per_scan))
        self.socket_timeout_spin.setValue(float(cfg.socket_timeout_s))
        self.rpc_timeout_spin.setValue(float(cfg.rpc_timeout_s))
        self.submit_timeout_spin.setValue(float(cfg.submit_timeout_s))
        self.work_poll_interval_spin.setValue(float(cfg.work_poll_interval_s))
        self.hashrate_report_interval_spin.setValue(float(cfg.hashrate_report_interval_s))
        self.idle_sleep_ms_spin.setValue(int(round(float(cfg.idle_sleep_s) * 1000.0)))

    def _collect_config(self) -> EtcMinerConfig:
        local_work_size = int(self.local_work_size_spin.value())

        return EtcMinerConfig.from_mapping(
            {
                "host": self.host_edit.text().strip(),
                "port": int(self.port_spin.value()),
                "login": self.login_edit.text().strip(),
                "password": self.password_edit.text().strip() or "x",
                "agent": self.agent_edit.text().strip() or "OpenCL-ETC/1.0",
                "use_tls": self.use_tls_check.isChecked(),
                "scan_backend": self.scan_backend_combo.currentText(),
                "allow_backend_fallbacks": self.allow_fallbacks_check.isChecked(),
                "strict_real_hashing": self.strict_real_hashing_check.isChecked(),
                "dry_run_submissions": self.dry_run_submissions_check.isChecked(),
                "native_dll_path": self.native_dll_edit.text().strip(),
                "opencl_loader": self.opencl_loader_edit.text().strip(),
                "kernel_path": self.kernel_path_edit.text().strip(),
                "build_options": self.build_options_edit.text().strip(),
                "platform_index": int(self.platform_spin.value()),
                "device_index": int(self.device_spin.value()),
                "local_work_size": None if local_work_size <= 0 else local_work_size,
                "opencl_require_full_dag": self.opencl_require_full_dag_check.isChecked(),
                "opencl_verify_candidates": self.opencl_verify_candidates_check.isChecked(),
                "opencl_scan_window_nonces": int(self.opencl_scan_window_spin.value()),
                "native_scan_window_nonces": int(self.native_scan_window_spin.value()),
                "python_scan_window_nonces": int(self.python_scan_window_spin.value()),
                "max_results_per_scan": int(self.max_results_spin.value()),
                "socket_timeout_s": float(self.socket_timeout_spin.value()),
                "rpc_timeout_s": float(self.rpc_timeout_spin.value()),
                "submit_timeout_s": float(self.submit_timeout_spin.value()),
                "work_poll_interval_s": float(self.work_poll_interval_spin.value()),
                "hashrate_report_interval_s": float(self.hashrate_report_interval_spin.value()),
                "idle_sleep_s": float(self.idle_sleep_ms_spin.value()) / 1000.0,
            }
        )

    def _refresh_devices(self, initial: bool = False) -> None:
        current_text = self.device_combo.currentText()

        self.device_combo.blockSignals(True)
        self.device_combo.clear()

        try:
            devices = OpenCLEtchashScanner.list_devices()
            if not devices:
                self.device_combo.addItem("No OpenCL devices found", (-1, -1))
            else:
                for item in devices:
                    label = f"P{item.platform_index}/D{item.device_index} - {item.platform_name} / {item.device_name}"
                    self.device_combo.addItem(label, (item.platform_index, item.device_index))
        except Exception as exc:
            self.device_combo.addItem("OpenCL device enumeration failed", (-1, -1))
            if not initial:
                self._append_log_direct(f"[gui] OpenCL device refresh failed: {exc}")

        self.device_combo.blockSignals(False)

        if current_text:
            idx = self.device_combo.findText(current_text)
            if idx >= 0:
                self.device_combo.setCurrentIndex(idx)

        if self.device_combo.count() > 0 and self.device_combo.currentIndex() < 0:
            self.device_combo.setCurrentIndex(0)

        self._device_selected(self.device_combo.currentIndex())

    def _device_selected(self, index: int) -> None:
        data = self.device_combo.itemData(index)
        if not isinstance(data, tuple) or len(data) != 2:
            return
        platform_index, device_index = data
        if platform_index >= 0:
            self.platform_spin.setValue(int(platform_index))
        if device_index >= 0:
            self.device_spin.setValue(int(device_index))

    def _sync_backend_ui(self) -> None:
        backend = self.scan_backend_combo.currentText().strip().lower()
        opencl_relevant = backend in {"opencl", "auto"}
        self.opencl_loader_edit.setEnabled(opencl_relevant)
        self.kernel_path_edit.setEnabled(opencl_relevant)
        self.build_options_edit.setEnabled(opencl_relevant)
        self.device_combo.setEnabled(opencl_relevant)
        self.refresh_devices_button.setEnabled(opencl_relevant)
        self.platform_spin.setEnabled(opencl_relevant)
        self.device_spin.setEnabled(opencl_relevant)
        self.local_work_size_spin.setEnabled(opencl_relevant)
        self.opencl_require_full_dag_check.setEnabled(opencl_relevant)
        self.opencl_verify_candidates_check.setEnabled(opencl_relevant)
        self.opencl_scan_window_spin.setEnabled(opencl_relevant)

        native_relevant = backend in {"native", "python", "opencl", "auto"}
        self.native_dll_edit.setEnabled(native_relevant)

        self.native_scan_window_spin.setEnabled(backend in {"native", "auto"})
        self.python_scan_window_spin.setEnabled(backend in {"python", "auto"})

    def _start_miner(self) -> None:
        if self.thread is not None and self.thread.isRunning():
            return

        try:
            cfg = self._collect_config()
        except Exception as exc:
            QMessageBox.critical(self, "Invalid Configuration", str(exc))
            return

        if not cfg.login:
            QMessageBox.warning(self, "Missing Login", "Enter your ETC pool login in wallet.worker form.")
            return

        if not cfg.host:
            QMessageBox.warning(self, "Missing Host", "Enter a pool host.")
            return

        self.accepted_count = 0
        self.rejected_count = 0
        self.last_job_id = "-"
        self.last_nonce = "-"
        self.last_epoch = "-"
        self.last_hashrate = "-"
        self.current_status = "starting"
        self.current_scanner = cfg.normalized_scan_backend()
        self._update_cards()

        self._save_config()
        self._append_log_direct("[gui] starting miner...")

        self.thread = MinerThread(cfg)
        self.thread.status_signal.connect(self._handle_worker_status)
        self.thread.finished_signal.connect(self._handle_worker_finished)
        self.thread.start()

        self.backend_card.set_value(self.current_scanner)
        self.side_scanner_value.setText(self.current_scanner)
        self.right_tabs.setCurrentIndex(0)
        self._sync_button_state(running=True)

    def _stop_miner(self) -> None:
        if self.thread is None:
            return
        self._append_log_direct("[gui] stop requested")
        self.thread.request_stop()
        self._sync_button_state(running=False)

    def _handle_worker_finished(self) -> None:
        self._poll_worker_logs()
        self._append_log_direct("[gui] worker stopped")
        self.current_status = "stopped"
        self._update_cards()
        self._sync_button_state(running=False)

        if self.thread is not None:
            try:
                self.thread.quit()
                self.thread.wait(1000)
            except Exception:
                pass
            self.thread = None

    def _sync_button_state(self, running: bool) -> None:
        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running)

    def _handle_worker_status(self, status: str) -> None:
        self.current_status = str(status or "unknown")
        self._update_cards()
        self._append_log_direct(f"[status] {self.current_status}")

    def _poll_worker_logs(self) -> None:
        if self.thread is None:
            return

        try:
            lines = self.thread.drain_logs(MAX_LOGS_PER_POLL)
        except Exception as exc:
            self._append_log_direct(f"[gui] failed to drain worker logs: {exc}")
            return

        if not lines:
            return

        for line in lines:
            safe_line = str(line)
            try:
                self._parse_log_for_cards(safe_line)
            except Exception as exc:
                self._append_log_direct(f"[gui] log parse error: {exc}")
            self._append_log_direct(safe_line)

    def _append_log_direct(self, line: str) -> None:
        text = str(line)
        self.log_lines.append(text)

        if len(self.log_lines) > MAX_LOG_LINES:
            extra = len(self.log_lines) - MAX_LOG_LINES
            del self.log_lines[:extra]

        text_filter = self.log_filter_edit.text().strip().lower()
        if text_filter and text_filter not in text.lower():
            return

        self.log_edit.appendPlainText(text)

        if self.autoscroll_check.isChecked():
            cursor = self.log_edit.textCursor()
            cursor.movePosition(QTextCursor.End)
            self.log_edit.setTextCursor(cursor)

    def _rebuild_log_view(self) -> None:
        filt = self.log_filter_edit.text().strip().lower()
        self.log_edit.clear()

        if filt:
            lines = [line for line in self.log_lines if filt in line.lower()]
        else:
            lines = list(self.log_lines)

        if lines:
            self.log_edit.setPlainText("\n".join(lines))

        if self.autoscroll_check.isChecked():
            cursor = self.log_edit.textCursor()
            cursor.movePosition(QTextCursor.End)
            self.log_edit.setTextCursor(cursor)

    def _clear_log(self) -> None:
        self.log_lines.clear()
        self.log_edit.clear()

    def _save_log(self) -> None:
        default_path = os.path.join(_logs_dir(), "etc_miner_log.txt")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Log",
            default_path,
            "Text Files (*.txt);;All Files (*)",
        )
        if not path:
            return

        try:
            with open(path, "w", encoding="utf-8") as file:
                file.write("\n".join(self.log_lines))
            self._append_log_direct(f"[gui] log saved to {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Save Log Failed", str(exc))

    def _parse_log_for_cards(self, line: str) -> None:
        if "[worker] scanner=" in line:
            scanner_name = line.split("scanner=", 1)[1].strip()
            self.current_scanner = scanner_name

        m_job = re.search(r"(?:\[worker\] new_work|\[pool\] new_work)\s+job_id=([^\s]+)", line)
        if m_job:
            self.last_job_id = m_job.group(1)

        m_epoch = re.search(r"epoch=([0-9]+)", line)
        if m_epoch:
            self.last_epoch = m_epoch.group(1)

        m_nonce = re.search(r"nonce=(0x[0-9a-fA-F]+|[0-9a-fA-F]{8,16})", line)
        if m_nonce:
            self.last_nonce = m_nonce.group(1)

        m_hashrate = re.search(r"\[hashrate\]\s+current=([0-9.]+\s+[kMGT]?H/s)", line)
        if m_hashrate:
            self.last_hashrate = m_hashrate.group(1)

        if "[submit] accepted" in line:
            self.accepted_count += 1

        if "[submit] rejected" in line:
            self.rejected_count += 1

        self._update_cards()

    def _update_cards(self) -> None:
        self.status_card.set_value(self.current_status)
        self.backend_card.set_value(self.current_scanner)
        self.job_card.set_value(self.last_job_id)
        self.epoch_card.set_value(self.last_epoch)
        self.hashrate_card.set_value(self.last_hashrate)
        self.accepted_card.set_value(str(self.accepted_count))
        self.rejected_card.set_value(str(self.rejected_count))
        self.nonce_card.set_value(self.last_nonce)

        self.side_status_value.setText(self.current_status)
        self.side_scanner_value.setText(self.current_scanner)
        self.side_epoch_value.setText(self.last_epoch)
        self.side_hashrate_value.setText(self.last_hashrate)
        self.header_status_label.setText(self.current_status.upper())

    def _browse_native_dll(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select EthereumClassicProject DLL",
            self.native_dll_edit.text().strip() or _base_dir(),
            "DLL Files (*.dll);;All Files (*)",
        )
        if path:
            self.native_dll_edit.setText(path)

    def _browse_kernel(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select ETChash OpenCL Kernel",
            self.kernel_path_edit.text().strip() or _base_dir(),
            "OpenCL Files (*.cl);;All Files (*)",
        )
        if path:
            self.kernel_path_edit.setText(path)

    def closeEvent(self, event: QCloseEvent) -> None:
        try:
            self._log_poll_timer.stop()
        except Exception:
            pass

        if self.thread is not None and self.thread.isRunning():
            try:
                self.thread.request_stop()
                self.thread.wait(3000)
            except Exception:
                pass

        event.accept()


def run() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("Ethereum Classic Miner Control Panel")
    app.setStyle("Fusion")

    font = app.font()
    font.setPointSize(10)
    app.setFont(font)

    window = EthereumClassicMinerWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    run()