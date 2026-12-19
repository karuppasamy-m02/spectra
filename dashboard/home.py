"""Main Streamlit home application for SPECTRA AI."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from dashboard.components.api_client import SpectraAPIClient
from dashboard.pages.views import (
    render_autonomous_control,
    render_fog_visibility,
    render_hardware_connections,
    render_lane_analysis,
    render_live_camera,
    render_manual_control,
    render_object_detection,
    render_obstacle_monitoring,
    render_overview,
    render_settings,
    render_system_logs,
    render_traffic_intelligence,
)

PAGES = {
    "Overview": render_overview,
    "Live Camera": render_live_camera,
    "Object Detection": render_object_detection,
    "Traffic Intelligence": render_traffic_intelligence,
    "Lane Analysis": render_lane_analysis,
    "Fog and Visibility": render_fog_visibility,
    "Obstacle Monitoring": render_obstacle_monitoring,
    "Autonomous Control": render_autonomous_control,
    "Manual Control": render_manual_control,
    "Hardware Connections": render_hardware_connections,
    "System Logs": render_system_logs,
    "Settings": render_settings,
}


def run_dashboard() -> None:
    st.set_page_config(
        page_title="SPECTRA AI — Autonomous Vehicle Control",
        page_icon="🛰️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    css_path = Path(__file__).resolve().parent / "styles" / "theme.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

    api = SpectraAPIClient()
    ok_health, health = api.get("/api/system/health")

    with st.sidebar:
        st.markdown("### SPECTRA AI")
        st.caption("Smart Perception & Environmental Control")
        if ok_health:
            if health.get("simulation_mode"):
                st.markdown('<span class="spectra-badge-sim">SIMULATION MODE</span>', unsafe_allow_html=True)
            elif health.get("hardware_connected"):
                st.markdown('<span class="spectra-badge-ok">HARDWARE CONNECTED</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="spectra-badge-warn">HARDWARE NOT CONNECTED</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="spectra-badge-err">BACKEND OFFLINE</span>', unsafe_allow_html=True)

        st.divider()
        page_name = st.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")
        st.divider()
        # Always-visible Emergency Stop control
        if st.button("🛑 EMERGENCY STOP", type="primary", use_container_width=True):
            ok_e, resp = api.post("/api/vehicle/emergency-stop", {"reason": "Dashboard EMERGENCY STOP button pressed."})
            if ok_e:
                st.error("EMERGENCY STOP ACTIVATED")
            else:
                st.error(resp.get("error", "Failed to send emergency stop."))

        if st.button("Refresh Now", use_container_width=True):
            st.rerun()

    st.markdown(
        """
        <div class="spectra-header">
            <div class="spectra-title">SPECTRA AI</div>
            <div class="spectra-subtitle">Smart Perception and Environmental Control for Robotic Autonomy</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    PAGES[page_name](api)
