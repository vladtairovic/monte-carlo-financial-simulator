"""Dashboard interativo do simulador Monte Carlo para BTC/USD."""

import os
from dataclasses import dataclass
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from monte_carlo.charts import final_chart, history_chart, projection_chart, returns_chart
from monte_carlo.market_data import SOURCE_URL, MarketData, MarketDataError, load_market, read_backup
from monte_carlo.simulation import Simulation, historical_validation, representative_paths, simulate
from monte_carlo.statistics import (
    PERCENTILES,
    LogStatistics,
    event_counts,
    log_statistics,
    percentiles,
    scenario_indices,
    summarize_scenarios,
)


STYLESHEET = Path(__file__).with_name(".streamlit") / "dashboard.css"
WINDOWS = (90, 180, 365)
HORIZONS = (7, 15, 30)
PATH_COUNTS = (100, 1_000, 10_000)


@dataclass(frozen=True)
class Settings:
    window: int
    days: int
    draws: int
    target: float
    seed: int



def number(value: float, decimals: int = 0) -> str:
    return f"{value:,.{decimals}f}".translate(str.maketrans(",.", ".,"))


def money(value: float) -> str:
    return f"US$ {number(value, 2)}"


def pct(value: float, decimals: int = 2) -> str:
    return f"{number(100 * value, decimals)}%"


def day(value: pd.Timestamp) -> str:
    return value.strftime("%d/%m/%Y")


def tone(value: float) -> str:
    if value > 0:
        return "positive"
    if value < 0:
        return "negative"
    return ""


def metrics(cards, grid="") -> None:
    items = []
    for label, value, note, style in cards:
        featured = "featured" if style == "featured" else ""
        items.append(f'<div class="metric-card {featured}"><p class="metric-label">{escape(label)}</p>'
                     f'<strong class="metric-value {style}">{escape(value)}</strong>'
                     f'<span class="metric-note">{escape(note)}</span></div>')
    st.html(f'<div class="metric-grid {grid}">{"".join(items)}</div>')


def section(index: str, anchor: str, title: str, description: str) -> None:
    tag = "h1" if index == "01" else "h2"
    st.html(f'<div class="section-title" id="{anchor}"><{tag}>'
            f'<span class="section-index" aria-hidden="true">{index}</span>{title}</{tag}><p>{description}</p></div>')


def table(label: str, headings, rows) -> None:
    header = "".join(f'<th scope="col">{escape(str(name))}</th>' for name in headings)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    st.html(f'<div class="calc-table" tabindex="0" role="region" aria-label="{escape(label)}">'
            f'<table aria-label="{escape(label)}"><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>')


def chart(figure, key: str, note: str = "") -> None:
    with st.container(border=True):
        st.plotly_chart(figure, width="stretch", theme=None, key=key,
                        config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})
        if note:
            st.html(f'<p class="chart-note">{escape(note)}</p>')


@st.cache_data(ttl=900, max_entries=2, show_spinner=False)
def cached_market(today: pd.Timestamp) -> MarketData:
    return load_market(today)


def render_formulas(close: pd.Series, stats: LogStatistics, result: Simulation,
                    quantiles: np.ndarray, target: float, counts: dict[str, int]) -> None:
    p0 = float(close.iloc[-1])
    draws, days = result.paths.shape
    with st.expander("Fundamentação matemática · 7 cálculos"):
        st.markdown("**1. Retorno logarítmico diário**")
        st.latex(r"r_t=\ln\!\left(\frac{P_t}{P_{t-1}}\right)")
        st.write(f"Cada retorno mede a variação entre dois fechamentos consecutivos. No par mais recente, "
                 f"Pₜ₋₁ = {money(float(close.iloc[-2]))} e Pₜ = {money(p0)}. O retorno logarítmico foi {pct(stats.returns[-1], 4)}.")
        st.markdown("**2. Média amostral**")
        st.latex(r"\mu=\frac{1}{n}\sum_{i=1}^n r_i")
        st.write(f"Cada rᵢ é um retorno observado. A média estima o centro dos retornos diários. "
                 f"Com n = {number(stats.returns.size)}, μ = {pct(stats.mean, 4)} ao dia.")
        st.markdown("**3. Variância amostral**")
        st.latex(r"s^2=\frac{\sum_{i=1}^{n}(r_i-\mu)^2}{n-1}")
        st.write(f"Mede a dispersão quadrática ao redor da média. O denominador usa {number(stats.returns.size - 1)} "
                 f"graus de liberdade. A variância em retorno decimal ao quadrado é {number(stats.variance, 8)}.")
        st.markdown("**4. Desvio padrão amostral**")
        st.latex(r"\sigma=\sqrt{s^2}")
        st.write(f"Expressa a dispersão na mesma unidade dos retornos. A volatilidade diária estimada é {pct(stats.std, 4)}.")
        st.markdown("**5. Simulação de Monte Carlo**")
        st.latex(r"Z_{j,t}\sim\mathcal{N}(0,1),\qquad P_{j,t+1}=P_{j,t}\exp(\mu+\sigma Z_{j,t})")
        st.write(f"j identifica a trajetória e t o dia. Cada Z é um choque independente da normal padrão. "
                 f"Usando μ = {pct(stats.mean, 4)}, σ = {pct(stats.std, 4)} e P₀ = {money(p0)}, "
                 f"foram geradas {number(draws)} trajetórias de {days} dias. Na primeira trajetória, "
                 f"P₁ = {money(float(result.paths[0, 0]))} e Pₜ no último dia = {money(float(result.final[0]))}.")
        st.markdown("**6. Percentis**")
        st.latex(r"P_k=Q_{k/100}(P_{1,T},\ldots,P_{N,T}),\qquad k\in\{5,20,50,80,95\}")
        st.write("T é o último dia, N é o número de trajetórias e Q é o quantil empírico interpolado. "
                 "O percentil k delimita aproximadamente k% dos preços finais ordenados.")
        st.write(" · ".join(f"P{k} = {money(float(value))}" for k, value in zip(PERCENTILES, quantiles, strict=True)))
        st.markdown("**7. Probabilidade empírica**")
        st.latex(r"\widehat{\Pr}(A)=\frac{1}{N}\sum_{j=1}^{N}\mathbf{1}\{P_{j,T}\in A\}")
        st.write(f"A representa um evento e o indicador vale 1 quando o preço final o satisfaz. "
                 f"Para terminar em {money(target)} ou acima, {number(counts['target'])} de {number(draws)} "
                 f"trajetórias satisfizeram o evento, uma proporção de {pct(counts['target'] / draws)}.")


def read_settings(p0: float) -> tuple[Settings, bool]:
    with st.sidebar:
        with st.form("parameters", border=False):
            window = st.selectbox(
                "Histórico de retornos", WINDOWS, index=2, format_func=lambda value: f"{value} dias", key="window",
            )
            days = st.selectbox(
                "Horizonte de projeção", HORIZONS, index=2, format_func=lambda value: f"{value} dias", key="days",
            )
            draws = st.selectbox("Trajetórias", PATH_COUNTS, index=2, format_func=number, key="draws")
            target = st.number_input(
                "Preço-alvo (USD)", min_value=0.01, max_value=100_000_000_000.0, value=round(p0 * 1.1, 2),
                step=100.0, format="%.2f", key="target",
            )
            seed = st.number_input(
                "Semente aleatória", min_value=0, max_value=2**32 - 1, value=42, step=1, key="seed",
            )
            submitted = st.form_submit_button("Executar simulação", type="primary", width="stretch")
        st.divider()
        st.html('<nav class="side-nav" aria-label="Seções do dashboard">'
                '<a href="#mercado">01　Visão geral do mercado</a>'
                '<a href="#analise">02　Análise estatística</a>'
                '<a href="#simulacao">03　Simulação de Monte Carlo</a>'
                '<a href="#resultados">04　Resultados e probabilidades</a></nav>')
    return Settings(window, days, draws, target, seed), submitted


def render_market(market: MarketData, close: pd.Series, stats: LogStatistics, p0: float) -> None:
    st.html('<div class="masthead"><div class="brand"><span class="btc-mark" aria-hidden="true">₿</span>'
            '<span>Simulador Monte Carlo</span><span class="ticker">BTC / USD</span></div>'
            f'<span class="source-badge">{escape(market.status)}</span></div>')
    if market.note:
        st.warning(market.note)

    section("01", "mercado", "Visão geral do mercado", "Fechamentos diários do Bitcoin e parâmetros estimados para a projeção.")
    metrics([
        ("Preço de referência", money(p0), f"Fechamento de {day(close.index[-1])} · UTC", "featured"),
        ("Período histórico", f"{day(close.index[0])} a {day(close.index[-1])}", "Janela de calibração", ""),
        ("Amostra", f"{number(len(close))} preços", f"{number(stats.returns.size)} retornos diários", ""),
        ("Retorno médio diário", pct(stats.mean, 4), "Média logarítmica", tone(stats.mean)),
        ("Variância amostral", number(stats.variance, 8), "Retorno decimal ao quadrado", ""),
        ("Desvio padrão diário", pct(stats.std, 4), "Volatilidade amostral", ""),
    ], "market-grid")
    chart(history_chart(close), "history")
    st.caption(f"Coleta em {market.collected_at:%d/%m/%Y às %H:%M} UTC · "
               f"Último fechamento usado em {day(close.index[-1])} UTC · [Yahoo Finance via yfinance]({SOURCE_URL})")


def render_returns(stats: LogStatistics) -> None:
    section("02", "analise", "Análise estatística", "Distribuição empírica dos retornos e ajuste normal com a média e o desvio padrão da amostra.")
    chart(returns_chart(stats), "returns", f"Média {pct(stats.mean, 4)} · Desvio padrão {pct(stats.std, 4)}")
    if stats.std == 0:
        st.info("Os retornos da amostra são constantes. A distribuição ajustada concentra toda a massa num único ponto.")
    st.caption("A normal é uma hipótese simplificadora. Retornos reais podem apresentar assimetria, caudas mais pesadas e volatilidade variável.")


def render_projection(close: pd.Series, result: Simulation, daily: np.ndarray,
                      selected: tuple[np.ndarray, ...], seed: int) -> None:
    draws, days = result.paths.shape
    section("03", "simulacao", "Simulação de Monte Carlo", "As projeções partem do último fechamento e usam choques diários independentes.")
    shown = sum(len(indices) for indices in selected)
    metrics([
        ("Trajetórias executadas", number(draws), f"Horizonte de {days} dias · semente {number(seed)}", ""),
        ("Variações simuladas", number(draws * days), f"Matriz float64 de {number(result.paths.nbytes / 1e6, 2)} MB", ""),
        ("Tempo do motor", f"{number(result.seconds * 1e3, 2)} ms", "Sorteio e cálculo dos preços", ""),
    ])
    chart(projection_chart(close, result.paths, daily, selected), "projection",
          f"{number(shown)} trajetórias exibidas de {number(draws)} executadas. P5, P50 e P95 usam todos os resultados de cada dia.")


def render_results(p0: float, result: Simulation, quantiles: np.ndarray,
                   groups: tuple[np.ndarray, ...], target: float, counts: dict[str, int]) -> None:
    draws, days = result.paths.shape
    scenarios = summarize_scenarios(result.final, groups, p0)
    section("04", "resultados", "Resultados e probabilidades", f"Preços no fim de {days} dias e proporções dos eventos simulados.")
    metrics([
        ("Valorização", pct(counts["up"] / draws), f"{number(counts['up'])} acima da referência", "positive"),
        ("Desvalorização", pct(counts["down"] / draws), f"{number(counts['down'])} abaixo da referência", "negative"),
        ("Sem variação", pct(counts["equal"] / draws), f"{number(counts['equal'])} iguais à referência", ""),
        ("Alta superior a 10%", pct(counts["up10"] / draws), f"Acima de {money(p0 * 1.1)}", "positive"),
        ("Queda superior a 10%", pct(counts["down10"] / draws), f"Abaixo de {money(p0 * .9)}", "negative"),
        ("No preço-alvo ou acima", pct(counts["target"] / draws), f"{money(target)} no último dia", ""),
    ], "probabilities")
    chart(final_chart(result.final, groups, quantiles), "final")
    metrics([
        ("Preço médio projetado", money(float(result.final.mean())), f"Média dos {number(draws)} preços finais", ""),
        ("Preço mediano projetado", money(float(quantiles[2])), "P50 dos preços finais", ""),
        ("Intervalo central de 90%", f"{money(quantiles[0])} a {money(quantiles[-1])}", "P5–P95 dos preços finais", ""),
    ])
    table("Percentis dos preços finais", (f"P{p}" for p in PERCENTILES),
          [[money(float(value)) for value in quantiles]])

    st.subheader("Cenários por preço final")
    scenario_rows = []
    for item in scenarios:
        if item.count:
            scenario_rows.append((item.name, number(item.count), f"{money(item.minimum)} a {money(item.maximum)}",
                                  money(item.mean), money(item.median), pct(item.mean_return)))
        else:
            scenario_rows.append((item.name, "0", "—", "—", "—", "—"))
    table("Estatísticas por cenário", ("Cenário", "Trajetórias", "Intervalo observado", "Média", "Mediana", "Retorno médio"), scenario_rows)
    st.caption("Pessimista reúne preços abaixo de P20, intermediário vai de P20 a P80 inclusive e otimista fica acima de P80. "
               "As classes se aproximam de 20% / 60% / 20%, com possíveis diferenças por empates. "
               "As probabilidades de alta e queda comparam cada preço final ao fechamento de referência.")


def render_convergence(p0: float, stats: LogStatistics, result: Simulation, seed: int) -> None:
    draws, days = result.paths.shape
    with st.expander("Convergência estatística"):
        st.write("As três amostras usam a mesma janela, horizonte, preço inicial e semente. As amostras menores são prefixos "
                 "da maior. Pela Lei dos Grandes Números, aumentar a amostra tende a estabilizar médias e proporções. "
                 "O erro amostral típico de uma proporção cai com 1/√N, e uma sequência observada pode oscilar.")
        largest = PATH_COUNTS[-1]
        convergence = result if draws == largest else simulate(p0, stats.mean, stats.std, largest, days, seed)
        rows = []
        for size in PATH_COUNTS:
            final = convergence.final[:size]
            low, _, median, _, high = percentiles(final)
            rows.append((number(size), money(float(final.mean())), money(median), pct(float(np.mean(final > p0))),
                         f"{money(low)} a {money(high)}"))
        table("Comparação de convergência", ("Trajetórias", "Preço médio", "P50", "Valorização", "P5–P95"), rows)


def render_backtest(close: pd.Series, settings: Settings) -> None:
    with st.expander("Validação histórica"):
        backtest = historical_validation(
            close, settings.window, settings.days, settings.draws, settings.seed,
        )
        inside = backtest.lower <= backtest.observed <= backtest.upper
        st.write(f"A calibração usa {settings.window} retornos até o fechamento de {day(backtest.cutoff)}. "
                 f"O preço de partida foi {money(backtest.initial)} e a observação veio {settings.days} dias depois, em {day(backtest.observed_date)}.")
        table("Resultado da validação histórica", ("Preço observado", "Mediana projetada", "P5–P95 projetado", "Preços simulados ≤ observado"),
              [(money(backtest.observed), money(backtest.median), f"{money(backtest.lower)} a {money(backtest.upper)}",
                pct(backtest.empirical_rank))])
        st.caption(f"O preço observado ficou {'dentro' if inside else 'fora'} da faixa projetada. "
                   "Um único ponto de corte ilustra o procedimento e é insuficiente para estimar a cobertura do intervalo.")


def load_dashboard_data(offline: bool) -> MarketData:
    today = pd.Timestamp.now(tz="UTC").normalize()
    if offline:
        return read_backup(today)
    with st.spinner("Consultando os fechamentos de BTC/USD…", show_time=True):
        return cached_market(today)


def render_data_error(error: MarketDataError) -> None:
    st.title("Simulador Monte Carlo")
    st.error(str(error))
    st.markdown(
        "Para obter o histórico real e preparar o modo offline, desative a opção "
        "**Usar somente o CSV local** ou execute o comando abaixo com acesso à internet."
    )
    st.code("python -m monte_carlo.market_data", language="powershell")
    if st.button("Tentar novamente"):
        cached_market.clear()
        st.rerun()


def main() -> None:
    st.set_page_config(page_title="Monte Carlo | Bitcoin", page_icon="₿", layout="wide")
    st.html(STYLESHEET)

    with st.sidebar:
        st.html('<p class="side-title">Parâmetros</p><p class="side-note">Defina a amostra e o horizonte da projeção.</p>')
        offline = st.checkbox(
            "Usar somente o CSV local", value=os.getenv("MONTE_CARLO_OFFLINE") == "1", key="offline",
        )

    try:
        market = load_dashboard_data(offline)
    except MarketDataError as error:
        render_data_error(error)
        return

    p0 = float(market.close.iloc[-1])
    settings, submitted = read_settings(p0)
    close = market.close.iloc[-(settings.window + 1):]
    stats = log_statistics(close.to_numpy())

    run_key = (
        market.collected_at, close.index[-1], p0, settings.window,
        settings.days, settings.draws, settings.seed, offline,
    )
    if submitted or st.session_state.get("run_key") != run_key:
        st.session_state["result"] = simulate(
            p0, stats.mean, stats.std, settings.draws, settings.days, settings.seed,
        )
        st.session_state["run_key"] = run_key

    result = st.session_state["result"]
    daily = percentiles(result.paths, axis=0)
    quantiles = daily[:, -1]
    groups = scenario_indices(result.final, quantiles[1], quantiles[3])
    selected = representative_paths(result.final, groups)
    counts = event_counts(result.final, p0, settings.target)

    render_market(market, close, stats, p0)
    render_returns(stats)
    render_formulas(close, stats, result, quantiles, settings.target, counts)
    render_projection(close, result, daily, selected, settings.seed)
    render_results(p0, result, quantiles, groups, settings.target, counts)
    render_convergence(p0, stats, result, settings.seed)
    render_backtest(market.close, settings)
    st.caption("Simulação acadêmica. Os cenários descrevem resultados condicionados à amostra histórica e às hipóteses do modelo. "
               "Preços reais podem ficar fora da faixa projetada.")


if __name__ == "__main__":
    main()
