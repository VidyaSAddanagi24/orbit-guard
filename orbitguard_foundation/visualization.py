
import numpy as np
import plotly.graph_objects as go

from orbitguard.config import EARTH_RADIUS_KM


def create_scene(objects, elapsed_seconds, trails=True):

    fig = go.Figure()

    # Earth
    u = np.linspace(0, 2 * np.pi, 45)
    v = np.linspace(0, np.pi, 25)

    x = EARTH_RADIUS_KM * np.outer(
        np.cos(u), np.sin(v)
    )
    y = EARTH_RADIUS_KM * np.outer(
        np.sin(u), np.sin(v)
    )
    z = EARTH_RADIUS_KM * np.outer(
        np.ones_like(u), np.cos(v)
    )

    fig.add_trace(go.Surface(
        x=x, y=y, z=z,
        colorscale="Blues",
        opacity=0.85,
        showscale=False,
        name="Earth"
    ))

    for obj in objects:
        position, _ = obj.state_at(elapsed_seconds)

        color = (
            "red" if obj.object_type == "Debris"
            else "cyan"
        )

        fig.add_trace(go.Scatter3d(
            x=[position[0]],
            y=[position[1]],
            z=[position[2]],
            mode="markers+text",
            marker=dict(size=6, color=color),
            text=[obj.name],
            textposition="top center",
            name=obj.name
        ))

        if trails:
            times = np.linspace(
                elapsed_seconds,
                elapsed_seconds + 600,
                100
            )

            path = np.array([
                obj.state_at(t)[0] for t in times
            ])

            fig.add_trace(go.Scatter3d(
                x=path[:, 0],
                y=path[:, 1],
                z=path[:, 2],
                mode="lines",
                line=dict(color=color, width=2),
                name=f"{obj.name} orbit"
            ))

    fig.update_layout(
        title="Live LEO Satellite and Debris Tracking",
        scene=dict(
            xaxis_title="X (km)",
            yaxis_title="Y (km)",
            zaxis_title="Z (km)",
            aspectmode="data",
            bgcolor="rgb(8,15,30)"
        ),
        paper_bgcolor="rgb(8,15,30)",
        font=dict(color="white"),
        height=650,
        margin=dict(l=0, r=0, t=50, b=0),
        legend=dict(font=dict(color="white"))
    )

    return fig
