"""All 12 interactive Streamlit dashboard views for SPECTRA AI."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.api_client import SpectraAPIClient


def _metric_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="spectra-card">
            <div class="spectra-card-label">{label}</div>
            <div class="spectra-card-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview(api: SpectraAPIClient) -> None:
    st.subheader("System Overview")
    ok_h, health = api.get("/api/system/health")
    _, veh = api.get("/api/vehicle/status")
    _, cam = api.get("/api/camera/status")
    _, det = api.get("/api/detection/results", params={"limit": 10})
    _, tl = api.get("/api/traffic/status")
    _, vis = api.get("/api/visibility/status")
    _, ultra = api.get("/api/sensors/distance")

    if not ok_h:
        st.error(health.get("error", "Flask backend is offline. Start it with: python backend/server.py"))
        return

    vehicle = veh.get("vehicle", {})
    camera = cam.get("camera", {})
    cam_fps = camera.get("health", {}).get("fps", 0.0)
    reading = ultra.get("reading", {})
    dist = reading.get("filtered_distance_cm")
    dist_str = f"{dist:.1f} cm ({reading.get('zone')})" if dist is not None else reading.get("zone", "DISCONNECTED")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _metric_card("Driving Mode", vehicle.get("state", {}).get("state", "UNKNOWN"))
    with c2:
        _metric_card("Camera FPS (Measured)", f"{cam_fps:.1f}")
    with c3:
        _metric_card("Ultrasonic Distance", dist_str)
    with c4:
        _metric_card("Traffic Signal", tl.get("traffic", {}).get("state", "UNKNOWN"))

    c5, c6, c7, c8 = st.columns(4)
    counts = det.get("latest", {}).get("counts", {})
    with c5:
        _metric_card("Detected Objects", str(sum(counts.values())))
    with c6:
        _metric_card("Visibility", vis.get("visibility", {}).get("classification", "UNKNOWN"))
    with c7:
        motor = vehicle.get("motor", {})
        _metric_card("Motor Status", f"{motor.get('direction', 'STOP')} ({motor.get('left_pwm', 0)}/{motor.get('right_pwm', 0)})")
    with c8:
        estop = vehicle.get("safety", {}).get("emergency_stopped", False)
        _metric_card("Emergency Stop", "ACTIVE" if estop else "READY")

    st.info(vehicle.get("disclaimer", "Prototype robotics system — not for public roads."))


def render_live_camera(api: SpectraAPIClient) -> None:
    st.subheader("Live Camera System (ESP32-CAM OV3660)")
    _, data = api.get("/api/camera/status")
    cam = data.get("camera", {})
    health = cam.get("health", {})

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Status", cam.get("status", "UNKNOWN"))
    col2.metric("Measured FPS", f"{health.get('fps', 0.0):.1f}")
    res = health.get("resolution", {})
    col3.metric("Resolution", f"{res.get('width', 0)}×{res.get('height', 0)}")
    lat = health.get("latency_ms")
    col4.metric("Latency", f"{lat:.1f} ms" if lat is not None else "N/A")

    view_mode = st.radio(
        "Frame view",
        ["raw", "annotated", "enhanced", "lane"],
        horizontal=True,
    )
    ok_img, img_bytes, err = api.get_bytes("/api/camera/frame", params={"mode": view_mode})
    if ok_img and img_bytes:
        st.image(img_bytes, caption=f"Live ESP32-CAM feed ({view_mode})", use_container_width=True)
    else:
        st.warning(f"No real camera frame available: {err}")

    b1, b2, b3 = st.columns(3)
    with b1:
        url = st.text_input("Camera Stream URL", value=cam.get("stream_url", "http://NOT_CONFIGURED/stream"))
    with b2:
        if st.button("Connect Camera", use_container_width=True):
            ok, resp = api.post("/api/camera/connect", {"stream_url": url})
            (st.success if ok else st.error)(resp.get("message", resp.get("error", "")))
    with b3:
        if st.button("Disconnect Camera", use_container_width=True):
            _, resp = api.post("/api/camera/disconnect")
            st.info(resp.get("message", "Disconnected."))
    if st.button("Save Snapshot"):
        ok, resp = api.post("/api/camera/snapshot")
        (st.success if ok else st.warning)(resp.get("path", resp.get("error", "")))


def render_object_detection(api: SpectraAPIClient) -> None:
    st.subheader("Real-Time Object Detection (YOLO)")
    _, stat = api.get("/api/detection/status")
    det_stat = stat.get("detection", {})
    model_stat = det_stat.get("model", {})

    c1, c2, c3 = st.columns(3)
    c1.metric("Model Status", model_stat.get("status", "UNKNOWN"))
    c2.metric("Confidence Threshold", f"{det_stat.get('confidence_threshold', 0.35):.2f}")
    inf = det_stat.get("latest_inference_ms")
    c3.metric("Inference Time", f"{inf:.1f} ms" if inf is not None else "N/A")

    if not model_stat.get("loaded", False):
        st.warning(model_stat.get("error", "YOLO model is not loaded. No fake detections are generated."))
        if st.button("Attempt Model Load"):
            ok, resp = api.post("/api/detection/load")
            (st.success if ok else st.error)(resp.get("message", ""))

    _, res = api.get("/api/detection/results", params={"limit": 50})
    latest = res.get("latest", {})
    dets = latest.get("detections", [])
    if dets:
        st.dataframe(pd.DataFrame(dets), use_container_width=True)
    else:
        st.info("No real detections available yet.")

    hist = res.get("history", [])
    if hist:
        st.subheader("Recent Detection History")
        df = pd.DataFrame(hist)
        counts = df["label"].value_counts().reset_index()
        counts.columns = ["label", "count"]
        fig = px.bar(counts, x="label", y="count", title="Detection Counts by Class")
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)


def render_traffic_intelligence(api: SpectraAPIClient) -> None:
    st.subheader("Traffic Light Intelligence")
    _, data = api.get("/api/traffic/status")
    tl = data.get("traffic", {})
    c1, c2, c3 = st.columns(3)
    c1.metric("Confirmed State", tl.get("state", "UNKNOWN"))
    c2.metric("Confidence", f"{tl.get('confidence', 0.0):.2f}")
    c3.metric("Confirmed Frames", f"{tl.get('confirmed_frames', 0)}/{tl.get('required_frames', 3)}")
    st.info(tl.get("decision_rule", "UNKNOWN: Do not assume green."))
    st.caption(tl.get("reason", ""))

    _, hist_resp = api.get("/api/traffic/history", params={"limit": 50})
    hist = hist_resp.get("history", [])
    if hist:
        st.dataframe(pd.DataFrame(hist), use_container_width=True)


def render_lane_analysis(api: SpectraAPIClient) -> None:
    st.subheader("Lane Analysis")
    _, data = api.get("/api/lane/status")
    lane = data.get("lane", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Status", lane.get("status", "NO_FRAME"))
    c2.metric("Confidence", f"{lane.get('confidence', 0.0):.2f}")
    off = lane.get("lateral_offset_px")
    c3.metric("Centre Deviation", f"{off:+.1f} px" if off is not None else "N/A")
    c4.metric("Steering Allowed", "YES" if lane.get("steering_allowed") else "NO")
    st.caption(lane.get("reason", ""))

    ok_img, img_bytes, _ = api.get_bytes("/api/camera/frame", params={"mode": "lane"})
    if ok_img and img_bytes:
        st.image(img_bytes, caption="Lane Overlay", use_container_width=True)
    else:
        st.info("Connect a real camera feed to visualize lane overlays.")


def render_fog_visibility(api: SpectraAPIClient) -> None:
    st.subheader("Fog Detection & Image Enhancement")
    _, data = api.get("/api/visibility/status")
    vis = data.get("visibility", {})
    metrics = vis.get("metrics", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Visibility", vis.get("classification", "UNKNOWN"))
    c2.metric("Contrast Score", f"{metrics.get('contrast_score', 0.0):.3f}")
    c3.metric("Local Contrast", f"{metrics.get('local_contrast_score', 0.0):.3f}")
    pm = vis.get("processing_ms")
    c4.metric("Processing Time", f"{pm:.1f} ms" if pm is not None else "N/A")
    st.warning(vis.get("safety_note", "Use original frame for safety-critical checks."))

    col1, col2 = st.columns(2)
    with col1:
        ok_raw, raw_bytes, _ = api.get_bytes("/api/camera/frame", params={"mode": "raw"})
        if ok_raw and raw_bytes:
            st.image(raw_bytes, caption="Original Frame", use_container_width=True)
    with col2:
        ok_enh, enh_bytes, _ = api.get_bytes("/api/camera/frame", params={"mode": "enhanced"})
        if ok_enh and enh_bytes:
            st.image(enh_bytes, caption="Enhanced Frame", use_container_width=True)

    st.divider()
    method = st.selectbox("Enhancement Method", ["clahe", "dcp", "contrast", "none", "learned"])
    gamma = st.slider("Gamma", 0.4, 2.5, 1.0, 0.1)
    wb = st.checkbox("Apply Gray-World White Balance", value=False)
    if st.button("Apply Enhancement Settings"):
        ok, resp = api.post("/api/visibility/enhance", {"method": method, "gamma": gamma, "white_balance": wb})
        (st.success if ok else st.error)("Updated enhancement pipeline." if ok else resp.get("error", ""))


def render_obstacle_monitoring(api: SpectraAPIClient) -> None:
    st.subheader("Obstacle Monitoring (Ultrasonic Sensor)")
    _, stat_resp = api.get("/api/sensors/status")
    _, dist_resp = api.get("/api/sensors/distance")
    ultra = stat_resp.get("ultrasonic", {})
    latest = dist_resp.get("reading", {})
    analysis = dist_resp.get("analysis", {})

    c1, c2, c3 = st.columns(3)
    c1.metric("Sensor Status", ultra.get("status", "DISCONNECTED"))
    d = latest.get("filtered_distance_cm")
    c2.metric("Distance (cm)", f"{d:.1f}" if d is not None else "N/A")
    c3.metric("Zone", latest.get("zone", "DISCONNECTED"))
    st.caption(ultra.get("note", ""))

    for r in analysis.get("reasons", []):
        st.write(f"- {r}")

    if latest.get("simulation") or ultra.get("status") == "SIMULATION MODE":
        st.markdown("#### Simulation Control (`SIMULATION MODE`)")
        sim_dist = st.slider("Simulated Ultrasonic Distance (cm)", 2.0, 250.0, 85.0, 1.0)
        if st.button("Set Simulated Distance"):
            ok, resp = api.post("/api/sensors/simulate-distance", {"distance_cm": sim_dist})
            (st.success if ok else st.error)(f"Simulated distance set to {sim_dist:.1f} cm" if ok else resp.get("error", ""))

    hist = stat_resp.get("history", [])
    if hist:
        df = pd.DataFrame(hist)
        valid_df = df[df["valid"] == True]  # noqa: E712
        if not valid_df.empty:
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=valid_df["filtered_distance_cm"], mode="lines+markers", name="Filtered cm"))
            fig.add_hline(y=ultra.get("thresholds_cm", {}).get("critical", 15), line_dash="dash", line_color="red")
            fig.update_layout(title="Ultrasonic Distance History", yaxis_title="cm", template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)


def render_autonomous_control(api: SpectraAPIClient) -> None:
    st.subheader("Autonomous Control")
    _, veh_resp = api.get("/api/vehicle/status")
    veh = veh_resp.get("vehicle", {})
    decision = veh.get("decision", {})
    state = veh.get("state", {})

    c1, c2, c3 = st.columns(3)
    c1.metric("Navigation State", state.get("state", "UNKNOWN"))
    c2.metric("Decision", decision.get("direction", "STOP"))
    c3.metric("Rule Priority", str(decision.get("priority_triggered", 0)))
    st.info(f"**{decision.get('rule_name', '')}**: {decision.get('explanation', '')}")

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Enable Autonomous Mode", use_container_width=True):
            ok, resp = api.post("/api/vehicle/mode", {"mode": "AUTONOMOUS"})
            (st.success if ok else st.error)(resp.get("message", resp.get("error", "")))
    with col_b:
        if st.button("Disable Autonomous (MANUAL)", use_container_width=True):
            ok, resp = api.post("/api/vehicle/mode", {"mode": "MANUAL"})
            (st.success if ok else st.error)(resp.get("message", resp.get("error", "")))


def render_manual_control(api: SpectraAPIClient) -> None:
    st.subheader("Manual Vehicle Control")
    _, veh_resp = api.get("/api/vehicle/status")
    veh = veh_resp.get("vehicle", {})
    safety = veh.get("safety", {})

    armed = safety.get("armed", False)
    estop = safety.get("emergency_stopped", False)
    st.write(f"**Armed:** `{'YES' if armed else 'NO'}` | **Emergency Stop:** `{'ACTIVE' if estop else 'CLEAR'}`")

    a1, a2, a3 = st.columns(3)
    with a1:
        if st.button("Arm Motors", use_container_width=True):
            ok, resp = api.post("/api/vehicle/arm", {"arm": True})
            (st.success if ok else st.error)(resp.get("message", resp.get("error", "")))
    with a2:
        if st.button("Disarm Motors", use_container_width=True):
            _, resp = api.post("/api/vehicle/arm", {"arm": False})
            st.info(resp.get("message", "Disarmed."))
    with a3:
        if st.button("Reset Emergency Stop", use_container_width=True):
            ok, resp = api.post("/api/vehicle/reset-estop", {"confirmation": "RESET_CONFIRMED"})
            (st.success if ok else st.error)(resp.get("message", resp.get("error", "")))

    speed_pct = st.slider("Speed (%)", 10, 100, 50, 5)
    st.markdown("#### Drive Controls (Real Backend API Calls)")
    _, mid, _ = st.columns([1, 1, 1])
    with mid:
        if st.button("FORWARD", use_container_width=True):
            ok, resp = api.post("/api/vehicle/command", {"direction": "FORWARD", "speed_pct": speed_pct})
            (st.success if ok else st.warning)(resp.get("ack", {}).get("message", resp.get("error", "")))

    l_col, s_col, r_col = st.columns(3)
    with l_col:
        if st.button("LEFT", use_container_width=True):
            ok, resp = api.post("/api/vehicle/command", {"direction": "LEFT", "speed_pct": speed_pct})
            (st.success if ok else st.warning)(resp.get("ack", {}).get("message", resp.get("error", "")))
    with s_col:
        if st.button("STOP", use_container_width=True):
            ok, resp = api.post("/api/vehicle/command", {"direction": "STOP", "speed_pct": 0})
            (st.info if ok else st.warning)(resp.get("ack", {}).get("message", resp.get("error", "")))
    with r_col:
        if st.button("RIGHT", use_container_width=True):
            ok, resp = api.post("/api/vehicle/command", {"direction": "RIGHT", "speed_pct": speed_pct})
            (st.success if ok else st.warning)(resp.get("ack", {}).get("message", resp.get("error", "")))

    _, bmid, _ = st.columns([1, 1, 1])
    with bmid:
        if st.button("BACKWARD", use_container_width=True):
            ok, resp = api.post("/api/vehicle/command", {"direction": "BACKWARD", "speed_pct": speed_pct})
            (st.success if ok else st.warning)(resp.get("ack", {}).get("message", resp.get("error", "")))


def render_hardware_connections(api: SpectraAPIClient) -> None:
    st.subheader("Hardware Connections")
    _, resp = api.get("/api/hardware/status")
    hw = resp.get("hardware", {})
    st.write(f"**Status:** `{hw.get('status_label', 'HARDWARE NOT CONNECTED')}` | **Active Transport:** `{hw.get('active_transport', 'WIFI_HTTP')}`")

    c1, c2, c3 = st.columns(3)
    c1.metric("Camera", "CONNECTED" if hw.get("camera_connected") else "NOT CONNECTED")
    c2.metric("ESP32 Motor Driver", "CONNECTED" if hw.get("connected") else "NOT CONNECTED")
    c3.metric("Ultrasonic Sensor", "CONNECTED" if hw.get("ultrasonic_connected") else "NOT CONNECTED")

    st.divider()
    transport = st.selectbox("Hardware Transport", ["WIFI_HTTP", "USB_SERIAL", "SIMULATOR"])
    esp_url = st.text_input("ESP32 Base URL", value=hw.get("esp32_wifi", {}).get("base_url", "http://NOT_CONFIGURED"))
    serial_port = st.text_input("Serial Port (optional)", value=hw.get("usb_serial", {}).get("port", ""))

    b1, b2 = st.columns(2)
    with b1:
        if st.button("Connect Hardware", use_container_width=True):
            ok, r = api.post(
                "/api/hardware/connect",
                {"transport": transport, "esp32_base_url": esp_url, "serial_port": serial_port},
            )
            (st.success if ok else st.error)(r.get("message", r.get("error", "")))
    with b2:
        if st.button("Disconnect Hardware", use_container_width=True):
            _, r = api.post("/api/hardware/disconnect")
            st.info("Hardware disconnected; safe stop issued.")


def render_system_logs(api: SpectraAPIClient) -> None:
    st.subheader("System Logs & CSV Export")
    severity = st.selectbox("Filter Severity", ["ALL", "INFO", "WARNING", "ERROR", "CRITICAL"])
    params = {"limit": 150}
    if severity != "ALL":
        params["severity"] = severity
    _, resp = api.get("/api/system/logs", params=params)
    logs = resp.get("logs", [])
    if logs:
        st.dataframe(pd.DataFrame(logs), use_container_width=True)
    else:
        st.info("No log entries found.")

    table = st.selectbox(
        "Export Table",
        [
            "system_events",
            "detection_records",
            "traffic_light_records",
            "obstacle_records",
            "visibility_records",
            "vehicle_commands",
            "hardware_sessions",
            "system_settings",
        ],
    )
    ok_csv, csv_bytes, err = api.get_bytes("/api/system/logs/export", params={"table": table})
    if ok_csv and csv_bytes is not None:
        st.download_button(
            label=f"Download {table}.csv",
            data=csv_bytes,
            file_name=f"{table}.csv",
            mime="text/csv",
        )
    elif err:
        st.warning(err)


def render_settings(api: SpectraAPIClient) -> None:
    st.subheader("System Settings")
    ok, resp = api.get("/api/system/config")
    if not ok:
        st.error(resp.get("error", "Could not load configuration."))
        return
    cfg = resp.get("config", {})
    with st.form("spectra_settings_form"):
        camera_url = st.text_input("Camera URL", value=cfg.get("camera_url", ""))
        esp32_url = st.text_input("ESP32 Base URL", value=cfg.get("esp32_base_url", ""))
        model_path = st.text_input("YOLO Model Path", value=cfg.get("model_path", "models/yolov8n.pt"))
        conf = st.slider("Detection Confidence", 0.05, 0.99, float(cfg.get("detection_confidence", 0.35)), 0.05)
        proc_fps = st.slider("Processing FPS", 0.5, 30.0, float(cfg.get("processing_fps", 5.0)), 0.5)
        crit_cm = st.number_input("Critical Obstacle Threshold (cm)", 5.0, 100.0, float(cfg.get("obstacle_critical_cm", 15.0)))
        warn_cm = st.number_input("Warning Obstacle Threshold (cm)", 10.0, 150.0, float(cfg.get("obstacle_warning_cm", 30.0)))
        caut_cm = st.number_input("Caution Obstacle Threshold (cm)", 15.0, 250.0, float(cfg.get("obstacle_caution_cm", 50.0)))
        submitted = st.form_submit_button("Save Settings")
        if submitted:
            ok_s, r = api.post(
                "/api/system/config",
                {
                    "camera_url": camera_url,
                    "esp32_base_url": esp32_url,
                    "model_path": model_path,
                    "detection_confidence": conf,
                    "processing_fps": proc_fps,
                    "obstacle_critical_cm": crit_cm,
                    "obstacle_warning_cm": warn_cm,
                    "obstacle_caution_cm": caut_cm,
                },
            )
            (st.success if ok_s else st.error)("Settings saved." if ok_s else r.get("error", ""))
