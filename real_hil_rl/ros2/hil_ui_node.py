"""hil_ui_node — PyQt5 intervention UI (DESIGN §6, §5). py3.10-compatible syntax.

Extends the gello PyQt5 GUI family: the ``_TriggerServiceButton`` non-blocking Trigger
state machine (ported from ``policy_run_gui.py``) + a background single-threaded ``rclpy``
spin so the Qt event loop never blocks on a service (gello ``gello_recorder_gui`` pattern).
All ROS-free decisions (button policy, labeling gate, §5 veto countdown, the status-relay
contract) live in :mod:`hil_ui_core` and are unit-tested there.

One window:
  * big **TAKE OVER / RETURN TO POLICY** toggle -> gateway ``~/take_over`` / ``~/return``;
  * status strip: gateway state; live bridge engage / reject reason ("hold GELLO still…");
    episode #, step #, reward-probability bar, achieved actor Hz, learner stats;
  * episode buttons: SUCCESS / FAILURE / RERECORD / **FP-VETO with the §5 3 s countdown**;
    structural gating so an episode can't end unlabeled when the classifier didn't fire;
  * E-STOP row: software stop via a gateway service (``~/estop``, see gap note) + a standing
    reminder that the physical UR e-stop is always primary.

The UI calls ONLY the ``hil_gateway`` node's std_srvs/Trigger services — never a bridge
service directly. Status arrives on ``/hil_status`` (the relay, :mod:`hil_status_relay_node`)
with ``/hil_gateway/state`` as a fallback so a bare M4 stack still shows gateway state.

Constructs headless under ``QT_QPA_PLATFORM=offscreen`` (no display needed).

PyQt5 is imported at module top (a stated robot-PC dep); rclpy is imported lazily so the
module imports on a box without a ROS env.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

# Make sibling ros2/ modules importable whether launched as a script or a module.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import hil_ui_core as UC  # noqa: E402

# Trigger state-machine tuning (same values as gello policy_run_gui / camera_viewer).
_SERVICE_CHECK_INTERVAL_S = 0.5
_CALL_TIMEOUT_S = 5.0
_RESULT_DISPLAY_S = 4.0
_REFRESH_HZ = 12.0

_BIG_BTN = "font-size: 15pt; padding: 12px 18px; min-height: 44px;"
_DANGER_BTN = "background-color: #cc3333; color: white; font-weight: bold;"
_VETO_BTN = "background-color: #dd8800; color: white; font-weight: bold;"


# ==================================================================== #
# _TriggerServiceButton — Qt port of gello's non-blocking Trigger button.
# ==================================================================== #
class _TriggerServiceButton:
    """One QPushButton + result QLabel driven through waiting / ready / in-flight /
    result-display, exactly like gello ``policy_run_gui._TriggerServiceButton``.

    All methods run on the Qt/main thread; the only cross-thread objects touched are the
    rclpy Future's ``.done()``/``.result()`` (completed by the background spin thread).
    ``not_ready_text`` customizes the disabled-because-service-absent label (used for the
    E-STOP gap note); ``dynamic_label`` (passed to :meth:`update`) overrides the resting
    label per tick (used for the live FP-veto countdown).
    """

    def __init__(self, label, ready_fn, call_fn, button, result_label,
                 on_success=None, on_click=None, not_ready_text=None, base_style=""):
        self.label = label
        self._ready_fn = ready_fn
        self._call_fn = call_fn
        self._button = button
        self._result_label = result_label
        self._on_success = on_success
        self._on_click = on_click
        self._not_ready_text = not_ready_text or "(waiting for gateway…)"
        self._base_style = base_style

        self.ready = False
        self._last_ready_check = 0.0
        self.future = None
        self.inflight_start = None
        self.result_text = None
        self.result_ok = False
        self.result_expiry = 0.0
        self._gate = False
        self._click_ctx = None

        button.clicked.connect(self._on_clicked)

    def in_flight(self):
        return self.future is not None

    def _on_clicked(self):
        now = time.monotonic()
        if self.in_flight():
            return
        if not self.ready or not self._gate:
            return
        self.result_text = None
        self.inflight_start = now
        if self._on_click is not None:
            # snapshot AT CLICK (e.g. which episode this label/veto refers to) so a
            # deferred on_success can't attribute the ack to a newer episode.
            try:
                self._click_ctx = self._on_click()
            except Exception:  # noqa: BLE001
                self._click_ctx = None
        try:
            self.future = self._call_fn()
        except Exception as exc:  # noqa: BLE001 - shutdown race etc.
            self.future = None
            self.inflight_start = None
            self.result_ok = False
            self.result_text = "call error: %s" % exc
            self.result_expiry = now + _RESULT_DISPLAY_S

    def update(self, now, gate, gate_hint=None, dynamic_label=None, danger=False):
        self._gate = gate
        if (now - self._last_ready_check) >= _SERVICE_CHECK_INTERVAL_S:
            self._last_ready_check = now
            self.ready = bool(self._ready_fn())
        self._poll(now)
        self._update_widgets(now, gate, gate_hint, dynamic_label, danger)

    def _poll(self, now):
        if self.future is None:
            return
        if self.future.done():
            try:
                resp = self.future.result()
                ok = bool(resp.success)
                msg = (resp.message or "").strip()
                text = msg or ("OK" if ok else "failed")
            except Exception as exc:  # noqa: BLE001
                ok, text = False, "call error: %s" % exc
            self.future = None
            self.inflight_start = None
            self.result_ok, self.result_text = ok, text
            self.result_expiry = now + _RESULT_DISPLAY_S
            if ok and self._on_success is not None:
                self._on_success(text, self._click_ctx)
        elif self.inflight_start is not None and \
                (now - self.inflight_start) > _CALL_TIMEOUT_S:
            try:
                self.future.cancel()
            except Exception:  # noqa: BLE001
                pass
            self.future = None
            self.inflight_start = None
            self.result_ok = False
            self.result_text = "timed out (>%.0fs)" % _CALL_TIMEOUT_S
            self.result_expiry = now + _RESULT_DISPLAY_S

    def _update_widgets(self, now, gate, gate_hint, dynamic_label, danger):
        base_label = dynamic_label or self.label
        style = _BIG_BTN + (self._base_style if not danger else _DANGER_BTN)
        if self.in_flight():
            self._button.setEnabled(False)
            self._button.setText("%s …" % base_label)
        elif not self.ready:
            self._button.setEnabled(False)
            self._button.setText("%s  %s" % (base_label, self._not_ready_text))
        elif not gate:
            self._button.setEnabled(False)
            self._button.setText("%s%s" % (
                base_label, ("  (%s)" % gate_hint) if gate_hint else ""))
        else:
            self._button.setEnabled(True)
            self._button.setText(base_label)
        self._button.setStyleSheet(style)

        if self.result_text is not None and now < self.result_expiry:
            ok = self.result_ok
            self._result_label.setText(
                ("OK: %s" if ok else "ERR: %s") % self.result_text[:80])
            self._result_label.setStyleSheet(
                "color: %s; font-weight: bold;" % ("#22aa22" if ok else "#cc3333"))
        else:
            self._result_label.setText("")


# ==================================================================== #
# HilUiRosNode — the ROS side (subs + service clients). Not a Node subclass
# (mirrors hil_gateway_node's wiring style) so the module imports without rclpy.
# ==================================================================== #
class HilUiRosNode:
    def __init__(self, node):
        from std_msgs.msg import String
        from std_srvs.srv import Trigger
        self._node = node
        self._Trigger = Trigger

        # latest status jsons (thread-safe: written in spin thread, read in Qt thread).
        self._lock = threading.Lock()
        self._relay_json = None
        self._gw_json = None

        node.create_subscription(String, UC.TOPIC_HIL_STATUS, self._on_relay, 10)
        # fallback so a bare M4 stack (no relay running) still shows gateway state.
        node.create_subscription(String, UC.TOPIC_GATEWAY_STATE, self._on_gw, 10)

        # one Trigger client per gateway service (created up-front; readiness polled).
        self._clients = {}
        for svc in (UC.SVC_TAKE_OVER, UC.SVC_RETURN, UC.SVC_SUCCESS, UC.SVC_FAILURE,
                    UC.SVC_RERECORD, UC.SVC_FP_VETO, UC.SVC_ESTOP):
            self._clients[svc] = node.create_client(Trigger, svc)

    def _on_relay(self, msg):
        try:
            j = json.loads(msg.data)
        except Exception:  # noqa: BLE001
            return
        with self._lock:
            self._relay_json = j

    def _on_gw(self, msg):
        try:
            j = json.loads(msg.data)
        except Exception:  # noqa: BLE001
            return
        with self._lock:
            self._gw_json = j

    def latest_merged(self):
        """Merged status for the controller: relay payload if present, with the latest
        gateway ``~/state`` fields overlaid (higher-rate, authoritative for gateway_state)."""
        with self._lock:
            relay = None if self._relay_json is None else dict(self._relay_json)
            gw = None if self._gw_json is None else dict(self._gw_json)
        if relay is None:
            return UC.merge_status(gateway=gw)
        if gw is not None:
            for k in ("gateway_state", "mux_source", "engaged"):
                if k in gw:
                    relay[k] = gw[k]
        return relay

    # -- service helpers used by _TriggerServiceButton -------------------- #
    def ready(self, svc):
        cli = self._clients.get(svc)
        return bool(cli is not None and cli.service_is_ready())

    def call(self, svc):
        cli = self._clients[svc]
        return cli.call_async(self._Trigger.Request())


# ==================================================================== #
# HilUiWindow — the Qt window.
# ==================================================================== #
class HilUiWindow(QMainWindow):
    def __init__(self, ros):
        super().__init__()
        self._ros = ros
        self._ctrl = UC.UiController()
        self.setWindowTitle("HIL-SERL Intervention UI")
        self._build_ui()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(int(1000.0 / _REFRESH_HZ))

    # ---- construction --------------------------------------------------- #
    def _build_ui(self):
        central = QWidget()
        outer = QVBoxLayout(central)

        # --- Row 1: TAKE OVER / RETURN toggle --------------------------- #
        toggle = QGroupBox("Control")
        tl = QHBoxLayout(toggle)
        self._btn_take = QPushButton("TAKE OVER")
        self._btn_take.setStyleSheet(_BIG_BTN)
        self._res_take = QLabel("")
        self._btn_return = QPushButton("RETURN TO POLICY")
        self._btn_return.setStyleSheet(_BIG_BTN)
        self._res_return = QLabel("")
        col_a = QVBoxLayout(); col_a.addWidget(self._btn_take); col_a.addWidget(self._res_take)
        col_b = QVBoxLayout(); col_b.addWidget(self._btn_return); col_b.addWidget(self._res_return)
        tl.addLayout(col_a, 1); tl.addLayout(col_b, 1)
        outer.addWidget(toggle)

        self._m_take = _TriggerServiceButton(
            "TAKE OVER", lambda: self._ros.ready(UC.SVC_TAKE_OVER),
            lambda: self._ros.call(UC.SVC_TAKE_OVER), self._btn_take, self._res_take)
        self._m_return = _TriggerServiceButton(
            "RETURN TO POLICY", lambda: self._ros.ready(UC.SVC_RETURN),
            lambda: self._ros.call(UC.SVC_RETURN), self._btn_return, self._res_return)

        # --- Row 2: status strip ---------------------------------------- #
        strip = QGroupBox("Status")
        sl = QVBoxLayout(strip)
        self._lbl_gateway = QLabel("gateway: ?")
        self._lbl_bridge = QLabel("bridge: -")
        self._lbl_episode = QLabel("episode -")
        self._lbl_learner = QLabel("learner: (no relay)")
        rew_row = QHBoxLayout()
        self._lbl_reward = QLabel("reward P: --")
        self._bar_reward = QProgressBar(); self._bar_reward.setRange(0, 100)
        self._bar_reward.setTextVisible(False); self._bar_reward.setFixedHeight(16)
        rew_row.addWidget(self._lbl_reward, 2); rew_row.addWidget(self._bar_reward, 3)
        for w in (self._lbl_gateway, self._lbl_bridge, self._lbl_episode):
            sl.addWidget(w)
        sl.addLayout(rew_row)
        sl.addWidget(self._lbl_learner)
        outer.addWidget(strip)

        # --- Row 3: episode labeling + FP-VETO -------------------------- #
        ep = QGroupBox("Episode")
        gl = QGridLayout(ep)
        self._btn_success = QPushButton("SUCCESS")
        self._btn_failure = QPushButton("FAILURE")
        self._btn_rerecord = QPushButton("RERECORD")
        self._btn_veto = QPushButton("FP-VETO")
        self._res_success = QLabel(""); self._res_failure = QLabel("")
        self._res_rerecord = QLabel(""); self._res_veto = QLabel("")
        gl.addWidget(self._btn_success, 0, 0); gl.addWidget(self._res_success, 1, 0)
        gl.addWidget(self._btn_failure, 0, 1); gl.addWidget(self._res_failure, 1, 1)
        gl.addWidget(self._btn_rerecord, 0, 2); gl.addWidget(self._res_rerecord, 1, 2)
        gl.addWidget(self._btn_veto, 0, 3); gl.addWidget(self._res_veto, 1, 3)
        outer.addWidget(ep)

        def _snap_ep():
            return self._ctrl.status.episode

        def _ack_label(_msg, ep):
            self._ctrl.note_label_submitted(ep)

        def _ack_veto(_msg, ep):
            self._ctrl.note_veto_submitted(ep)

        self._m_success = _TriggerServiceButton(
            "SUCCESS", lambda: self._ros.ready(UC.SVC_SUCCESS),
            lambda: self._ros.call(UC.SVC_SUCCESS), self._btn_success, self._res_success,
            on_success=_ack_label, on_click=_snap_ep)
        self._m_failure = _TriggerServiceButton(
            "FAILURE", lambda: self._ros.ready(UC.SVC_FAILURE),
            lambda: self._ros.call(UC.SVC_FAILURE), self._btn_failure, self._res_failure,
            on_success=_ack_label, on_click=_snap_ep)
        self._m_rerecord = _TriggerServiceButton(
            "RERECORD", lambda: self._ros.ready(UC.SVC_RERECORD),
            lambda: self._ros.call(UC.SVC_RERECORD), self._btn_rerecord, self._res_rerecord,
            on_success=_ack_label, on_click=_snap_ep)
        self._m_veto = _TriggerServiceButton(
            "FP-VETO", lambda: self._ros.ready(UC.SVC_FP_VETO),
            lambda: self._ros.call(UC.SVC_FP_VETO), self._btn_veto, self._res_veto,
            on_success=_ack_veto, on_click=_snap_ep)

        # --- Row 4: E-STOP ---------------------------------------------- #
        estop = QGroupBox("Emergency")
        el = QVBoxLayout(estop)
        self._btn_estop = QPushButton("E-STOP (software)")
        self._res_estop = QLabel("")
        note = QLabel("The physical UR e-stop is ALWAYS primary. Software stop needs the "
                      "gateway ~/estop service (M4 follow-up).")
        note.setWordWrap(True); note.setStyleSheet("color: #aa6600;")
        el.addWidget(self._btn_estop); el.addWidget(self._res_estop); el.addWidget(note)
        outer.addWidget(estop)

        self._m_estop = _TriggerServiceButton(
            "E-STOP (software)", lambda: self._ros.ready(UC.SVC_ESTOP),
            lambda: self._ros.call(UC.SVC_ESTOP), self._btn_estop, self._res_estop,
            not_ready_text="(no gateway ~/estop — use PHYSICAL e-stop)")

        self.setCentralWidget(central)

    # ---- periodic refresh (Qt thread) ---------------------------------- #
    def _refresh(self):
        now = time.time()
        merged = self._ros.latest_merged()
        self._ctrl.ingest(merged, now)
        sm = self._ctrl.status
        specs = self._ctrl.button_specs(now)

        # status strip
        self._lbl_gateway.setText(sm.gateway_line())
        self._lbl_bridge.setText(sm.bridge_line())
        self._lbl_episode.setText(sm.episode_line())
        self._lbl_reward.setText(sm.reward_line())
        self._bar_reward.setValue(int(round(sm.reward_fraction() * 100)))
        self._lbl_learner.setText(sm.learner_line())

        def drive(machine, key, dynamic_label=None):
            s = specs[key]
            machine.update(now, s.enabled, s.hint, dynamic_label=dynamic_label,
                           danger=s.danger)

        drive(self._m_take, "TAKE_OVER")
        drive(self._m_return, "RETURN")
        drive(self._m_success, "SUCCESS")
        drive(self._m_failure, "FAILURE")
        drive(self._m_rerecord, "RERECORD")
        # FP-VETO carries the live countdown label from the controller's spec.
        drive(self._m_veto, "FP_VETO", dynamic_label=specs["FP_VETO"].label)
        if specs["FP_VETO"].enabled:
            self._btn_veto.setStyleSheet(_BIG_BTN + _VETO_BTN)
        drive(self._m_estop, "ESTOP")


# ==================================================================== #
# entry point
# ==================================================================== #
def _spin(node):
    import rclpy
    ex = None
    try:
        from rclpy.executors import SingleThreadedExecutor
        ex = SingleThreadedExecutor()
        ex.add_node(node)
        ex.spin()
    except Exception:  # noqa: BLE001 - shutdown race
        pass
    finally:
        if ex is not None:
            ex.remove_node(node)


def main(args=None):
    import rclpy
    rclpy.init(args=args)
    node = rclpy.create_node("hil_ui")
    ros = HilUiRosNode(node)

    spin_thread = threading.Thread(target=_spin, args=(node,), daemon=True)
    spin_thread.start()

    app = QApplication.instance() or QApplication(sys.argv)
    win = HilUiWindow(ros)
    win.resize(560, 520)
    win.show()

    # keep SIGINT responsive (Qt otherwise swallows it).
    sigint = QTimer(); sigint.start(200); sigint.timeout.connect(lambda: None)
    try:
        app.exec_()
    finally:
        try:
            node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
