import streamlit as st
from charts import compliance_gauge

def dashboard_header():

    left,right=st.columns([5,1])

    with left:

        st.title("🦺 SiteSentinel AI")

        st.caption("Construction Site Safety Monitor")

    with right:

        st.success("ONLINE")

def kpi_cards():

    c1,c2,c3,c4=st.columns(4)

    with c1:

        st.metric("👷 Workers",12,"+2")

    with c2:

        st.metric("⚠ PPE Violations",3,"-1")

    with c3:

        st.metric("✔ Compliance","96.5%","+4%")

    with c4:

        st.metric("🚨 Active Alerts",2)

def body():

    left,right=st.columns([2.4,1])

    with left:

        st.subheader("🎥 Live Monitoring")

        video=st.empty()

    with right:

        st.subheader("Recent Alerts")

        st.error("Worker #14 : No Helmet")

        st.warning("Worker #3 : Restricted Zone")

        st.success("Worker #9 : PPE OK")

    return video

def analytics():

    left,right=st.columns(2)

    with left:

        st.plotly_chart(compliance_gauge(96),use_container_width=True)

    with right:

        st.subheader("Violation Log")

        st.dataframe({

            "Time":["12:01","12:05"],

            "Violation":["Helmet","Zone"],

            "Worker":[14,3]

        },use_container_width=True)