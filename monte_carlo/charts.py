"""Gráficos Plotly com unidades e informação de contexto no hover."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .statistics import LogStatistics, SCENARIOS


BLUE = "#7CA9FF"
RED = "#FF8391"
GREEN = "#59DDB3"
TEXT = "#DCE5F4"
MUTED = "#A3B2C8"
GRID = "#252F40"
SCENARIO_COLORS = (RED, BLUE, GREEN)
USD_HOVER = "US$ %{y:,.2f}<extra>%{fullData.name}</extra>"


def layout(fig: go.Figure, title: str, x: str, y: str, height: int = 360) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.02, y=0.97, yanchor="top", font=dict(size=17, color=TEXT)),
        height=height, margin=dict(l=10, r=14, t=79, b=14),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Arial, sans-serif", size=12, color=MUTED),
        legend=dict(orientation="h", xref="container", yref="container", x=0.02, y=0.90,
                    yanchor="top", font=dict(size=11)),
        hoverlabel=dict(bgcolor="#192437", bordercolor="#344664", font=dict(color=TEXT)),
        separators=",.", showlegend=True,
    )
    fig.update_xaxes(title=x, gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_yaxes(title=y, gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def history_chart(close: pd.Series) -> go.Figure:
    fig = go.Figure(go.Scatter(x=close.index.to_pydatetime(), y=close.to_numpy(), name="Fechamento diário",
                               mode="lines", line=dict(color=BLUE, width=2), fill="tozeroy",
                               fillcolor="rgba(124,169,255,.08)",
                               hovertemplate="%{x|%d/%m/%Y}<br>" + USD_HOVER))
    layout(fig, "Histórico de preços do Bitcoin", "Data do fechamento (UTC)", "Preço (USD)", 355)
    fig.update_xaxes(tickformat="%m/%Y")
    bottom, top = close.min(), close.max()
    pad = max((top - bottom) * 0.09, top * 0.005)
    fig.update_yaxes(range=[max(0, bottom - pad), top + pad], tickprefix="US$ ")
    return fig


def returns_chart(stats: LogStatistics) -> go.Figure:
    values = 100 * stats.returns
    mean, std = 100 * stats.mean, 100 * stats.std
    if std > 0:
        low = min(values.min(), mean - 3.5 * std)
        high = max(values.max(), mean + 3.5 * std)
        extent = (low, high)
    else:
        extent = (mean - 0.5, mean + 0.5)
    densities, edges = np.histogram(values, bins=30, range=extent, density=True)
    centers = (edges[:-1] + edges[1:]) / 2
    fig = go.Figure(go.Bar(x=centers, y=densities, width=np.diff(edges), name="Retornos observados",
                           marker_color="rgba(124,169,255,.56)", customdata=np.column_stack((edges[:-1], edges[1:])),
                           hovertemplate="%{customdata[0]:.2f}% a %{customdata[1]:.2f}%<br>Densidade %{y:.4f}<extra>%{fullData.name}</extra>"))
    if std > 0:
        x = np.linspace(*extent, 300)
        density = np.exp(-0.5 * ((x - mean) / std) ** 2) / (np.sqrt(2 * np.pi) * std)
        fig.add_scatter(x=x, y=density, name="Normal ajustada", mode="lines", line=dict(color="#A7C7FF", width=3),
                        hovertemplate="Retorno %{x:.2f}%<br>Densidade %{y:.4f}<extra>%{fullData.name}</extra>")
    return layout(fig, "Distribuição dos retornos logarítmicos", "Retorno logarítmico diário (%)", "Densidade (por p.p.)")


def projection_chart(close: pd.Series, paths: np.ndarray, daily: np.ndarray,
                     selected: tuple[np.ndarray, ...]) -> go.Figure:
    days = paths.shape[1]
    past = close.iloc[-(2 * days + 1):]
    p0 = float(past.iloc[-1])
    dates = pd.date_range(past.index[-1], periods=days + 1, freq="D").to_pydatetime()
    low, median, high = (np.r_[p0, daily[i]] for i in (0, 2, 4))
    fig = go.Figure()
    fig.add_scatter(x=dates, y=low, mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=dates, y=high, mode="lines", line=dict(width=0), fill="tonexty", name="Faixa P5–P95",
                    fillcolor="rgba(124,169,255,.17)", customdata=np.column_stack((low, high)),
                    hovertemplate="%{x|%d/%m/%Y}<br>P5 US$ %{customdata[0]:,.2f}<br>P95 US$ %{customdata[1]:,.2f}<extra></extra>")
    for name, color, indices in zip(SCENARIOS, SCENARIO_COLORS, selected, strict=True):
        if not indices.size:
            continue
        x = np.tile(np.r_[dates, None], indices.size)
        y = np.column_stack((np.full(indices.size, p0), paths[indices], np.full(indices.size, np.nan))).ravel()
        fig.add_scatter(x=x.tolist(), y=y, mode="lines", name=name, opacity=0.32,
                        line=dict(color=color, width=1), hovertemplate="%{x|%d/%m/%Y}<br>" + USD_HOVER)
    fig.add_scatter(x=past.index.to_pydatetime(), y=past.to_numpy(), name="Histórico", mode="lines",
                    line=dict(color="#E3EAF7", width=2.5), hovertemplate="%{x|%d/%m/%Y}<br>" + USD_HOVER)
    fig.add_scatter(x=dates, y=median, name="Mediana (P50)", mode="lines", line=dict(color=BLUE, width=3),
                    hovertemplate="%{x|%d/%m/%Y}<br>" + USD_HOVER)
    fig.add_vline(x=past.index[-1].isoformat(), line_dash="dot", line_color=MUTED, line_width=1)
    layout(fig, "Trajetórias de Monte Carlo", "Data (UTC)", "Preço BTC (USD)", 455)
    fig.update_layout(margin_t=105, hovermode="closest", legend_entrywidth=91)
    fig.update_xaxes(type="date", tickformat="%d/%m")
    fig.update_yaxes(tickprefix="US$ ")
    return fig


def final_chart(final: np.ndarray, groups: tuple[np.ndarray, ...], quantiles: np.ndarray) -> go.Figure:
    edges = np.histogram_bin_edges(final, bins=min(42, max(12, round(np.sqrt(final.size)))))
    centers = (edges[:-1] + edges[1:]) / 2
    fig = go.Figure()
    for name, color, indices in zip(SCENARIOS, SCENARIO_COLORS, groups, strict=True):
        counts, _ = np.histogram(final[indices], bins=edges)
        fig.add_bar(x=centers, y=counts, name=name, width=np.diff(edges) * 0.92, marker_color=color,
                    customdata=np.column_stack((edges[:-1], edges[1:])),
                    hovertemplate="US$ %{customdata[0]:,.2f} a US$ %{customdata[1]:,.2f}<br>%{y:d} trajetórias<extra>%{fullData.name}</extra>")
    p20, median, p80 = quantiles[1:4]
    for p, name in ((p20, "P20"), (median, "P50"), (p80, "P80")) if p20 < p80 else ((median, "P50"),):
        fig.add_vline(x=float(p), line_color=TEXT if name == "P50" else MUTED,
                      line_dash="dot", line_width=1, annotation_text=name, annotation_font_color=TEXT)
    layout(fig, "Distribuição dos preços no último dia", "Preço final (USD)", "Trajetórias por classe", 370)
    fig.update_layout(barmode="stack")
    fig.update_xaxes(tickprefix="US$ ")
    return fig
