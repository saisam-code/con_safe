import plotly.graph_objects as go

def compliance_gauge(value):

    fig=go.Figure(go.Indicator(

        mode="gauge+number",

        value=value,

        title={'text':"Compliance %"},

        gauge={

            'axis':{'range':[0,100]},

            'bar':{'color':"#46d37d"},

            'bgcolor':"#161b22",

            'borderwidth':0

        }

    ))

    fig.update_layout(

        paper_bgcolor="#161b22",

        font_color="white",

        margin=dict(l=20,r=20,t=30,b=10)

    )

    return fig