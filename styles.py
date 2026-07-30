import streamlit as st

def load_css():

    st.markdown("""
<style>

html, body, [class*="css"]{
    background:#0d1117;
    color:white;
    font-family:Inter,sans-serif;
}

/* hide default */
#MainMenu{
visibility:hidden;
}

footer{
visibility:hidden;
}

header{
visibility:hidden;
}

/* KPI cards */

.metric-card{

background:#161b22;

padding:20px;

border-radius:18px;

border:1px solid #2d333b;

box-shadow:0 0 20px rgba(255,166,0,.08);

transition:.3s;
}

.metric-card:hover{

transform:translateY(-4px);

border:1px solid #ffb347;

box-shadow:0 0 25px rgba(255,179,71,.4);

}

.metric-title{

font-size:15px;

color:#9da5b4;

}

.metric-value{

font-size:38px;

font-weight:bold;

}

.metric-sub{

color:#46d37d;

font-size:14px;

}

.alert-card{

background:#1b1b1b;

padding:15px;

border-left:5px solid #ff5757;

margin-bottom:12px;

border-radius:12px;

}

.section{

background:#161b22;

padding:18px;

border-radius:18px;

border:1px solid #2d333b;

}

</style>

""",unsafe_allow_html=True)