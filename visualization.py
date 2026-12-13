import numpy as np
import plotly.graph_objects as go

from orbitguard.orbital import orbit_path_for_object, state_for_object

def make_orbit_figure(objects, elapsed_seconds, selected_name, earth_radius_km):
    fig = go.Figure()

    # Earth sphere.
    u = np.linspace(0, 2 * np.pi, 48)
    v = np.linspace(0, np.pi, 28)
    x = earth_radius_km * np.outer(np.cos(u), np.sin(v))
    y = earth_radius_km * np.outer(np.sin(u), np.sin(v))
    z = earth_radius_km * np.outer(np.ones_like(u), np.cos(v))

    fig.add_trace(go.Surface(
        x=x, y=y, z=z,
        colorscale=[[0, "#123b68"], [0.5, "#2877a8"], [1, "#78b7c9"]],
        showscale=False,
        opacity=0.95,
        name="Earth",
        hoverinfo="skip",
    ))

    # Orbital paths and current object positions.
    for obj in objects:
        path = orbit_path_for_object(obj)
        state = state_for_object(obj, elapsed_seconds)
        pos = state["position_km"]
        is_selected = obj.name == selected_name

        fig.add_trace(go.Scatter3d(
            x=path[:, 0], y=path[:, 1], z=path[:, 2],
            mode="lines",
            line=dict(color=obj.color, width=3 if is_selected else 1.5),
            opacity=0.55 if is_selected else 0.25,
            name=f"{obj.name} orbit",
            hoverinfo="skip",
        ))

        fig.add_trace(go.Scatter3d(
            x=[pos[0]], y=[pos[1]], z=[pos[2]],
            mode="markers+text" if is_selected else "markers",
            marker=dict(
                size=8 if is_selected else 5,
                color=obj.color,
                line=dict(color="white", width=1 if is_selected else 0),
            ),
            text=[obj.name] if is_selected else None,
            textposition="top center",
            name=obj.name,
            hovertemplate=(
                f"<b>{obj.name}</b><br>"
                f"Type: {obj.object_type}<br>"
                "X: %{x:.1f} km<br>Y: %{y:.1f} km<br>Z: %{z:.1f} km"
                "<extra></extra>"
            ),
        ))

    extent = earth_radius_km + max(obj.altitude_km for obj in objects) + 1200
    fig.update_layout(
        height=650,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="#0b1220",
        font=dict(color="#e8eef7"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(0,0,0,0.25)",
        ),
        scene=dict(
            bgcolor="#0b1220",
            xaxis=dict(title="X (km)", range=[-extent, extent], backgroundcolor="#0b1220", gridcolor="#26364d"),
            yaxis=dict(title="Y (km)", range=[-extent, extent], backgroundcolor="#0b1220", gridcolor="#26364d"),
            zaxis=dict(title="Z (km)", range=[-extent, extent], backgroundcolor="#0b1220", gridcolor="#26364d"),
            aspectmode="cube",
            camera=dict(eye=dict(x=1.55, y=1.55, z=1.1)),
        ),
    )
    return fig
