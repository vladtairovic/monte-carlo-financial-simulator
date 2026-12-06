# Simulador de Monte Carlo para Bitcoin (BTC/USD)

Projeto da disciplina de Estatística Computacional. O painel usa fechamentos reais do Bitcoin para estimar a média e a volatilidade dos retornos diários. A partir desses valores, o método de Monte Carlo sorteia trajetórias de preço e estima a frequência de eventos, como terminar o período acima de um preço-alvo.

## Instalação e execução

Use Python 3.12. No PowerShell, abra a pasta do projeto e execute:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Em macOS ou Linux, use `.venv/bin/python` no lugar de `.\.venv\Scripts\python.exe`. O Streamlit normalmente abre o painel em [localhost:8501](http://localhost:8501).

### Modo offline

O projeto inclui `data/btc_usd_daily.csv` com 396 fechamentos reais coletados via yfinance em 06/12/2026, cobrindo de 05/11/2025 a 05/12/2026 em UTC. Com as dependências já instaladas, marque **Usar somente o CSV local** no painel. Para abrir diretamente nesse modo no PowerShell, execute:

```powershell
$env:MONTE_CARLO_OFFLINE = '1'
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Para atualizar o CSV antes da apresentação, execute o coletor com acesso à internet:

```powershell
.\.venv\Scripts\python.exe -m monte_carlo.market_data
```

## Dados e metodologia

O coletor solicita o campo `Close` diário de `BTC-USD` via yfinance. A janela termina no último dia completo em UTC, pois o fechamento do dia corrente ainda pode mudar. A aplicação exibe a fonte, a data da coleta e as datas da amostra utilizada. A consulta online tem cache de 15 minutos. Uma falha de consulta ativa o CSV e gera um aviso no painel. Se ambas as fontes estiverem indisponíveis, o painel explica a falha e oferece uma nova tentativa. [Histórico do Yahoo Finance](https://finance.yahoo.com/quote/BTC-USD/history/) · [Documentação do yfinance](https://ranaroussi.github.io/yfinance/reference/yfinance.price_history.html)

O pré-processamento remove datas inválidas e preços ausentes, não finitos ou não positivos. A série é ordenada, preservando o último registro válido por data duplicada. São usados os 396 fechamentos do bloco diário consecutivo mais recente que comporte essa janela. O procedimento evita interpolar preços ou considerar como diário um retorno calculado sobre vários dias.

A amostra padrão usa os 366 últimos fechamentos para obter 365 retornos e calibrar a projeção. Os 30 fechamentos adicionais permitem deslocar a janela de calibração na validação histórica. As janelas de 90 ou 180 retornos aplicam o mesmo procedimento com 91 ou 181 preços.

No painel, escolha a janela histórica, um horizonte de 7, 15 ou 30 dias, 100, 1.000 ou 10.000 trajetórias, a semente e o preço-alvo em USD. A primeira execução usa 365 retornos, 30 dias e 10.000 trajetórias, com semente 42 e alvo inicial próximo a 110% da referência. Clique em **Executar simulação** para aplicar os parâmetros do formulário.

## Fundamentação matemática

### 1. Retorno logarítmico diário

$$r_t=\ln\!\left(\frac{P_t}{P_{t-1}}\right)$$

$P_t$ é o preço de fechamento no dia $t$. Os retornos são aditivos no tempo porque $(\ln P_t - \ln P_{t-1})$ se cancela nos termos intermediários de uma soma. A interface informa os dois fechamentos mais recentes e o retorno calculado para esse par.

### 2. Média amostral

$$\mu=\frac{1}{n}\sum_{i=1}^n r_i$$

$n$ é a quantidade de retornos e $r_i$ é uma observação da amostra. A média estima o centro da distribuição dos retornos logarítmicos diários e entra diretamente na equação da simulação.

### 3. Variância amostral

$$s^2=\frac{1}{n-1}\sum_{i=1}^n(r_i-\mu)^2$$

A variância mede a dispersão quadrática em torno da média. O denominador $n-1$ considera o grau de liberdade usado para estimar essa média. A unidade é retorno decimal ao quadrado.

### 4. Desvio padrão amostral

$$\sigma=\sqrt{s^2}$$

O desvio padrão mede a dispersão na unidade dos retornos. No painel ele aparece como porcentagem diária. A curva normal do histograma tem centro $\mu$ e dispersão $\sigma$, com a densidade expressa por ponto percentual.

### 5. Simulação de Monte Carlo

$$Z_{j,t}\sim\mathcal N(0,1),\qquad P_{j,t+1}=P_{j,t}\exp(\mu+\sigma Z_{j,t})$$

$j$ identifica a trajetória e $t$ o dia. Os choques $Z_{j,t}$ são independentes no modelo. Todas as trajetórias partem de $P_0$, o último fechamento da amostra. Cada passo soma a média ao choque escalado pelo desvio padrão. Para obter os preços, o motor acumula os retornos simulados por trajetória, aplica a exponencial e multiplica pelo preço inicial. A configuração padrão gera 300.000 variações em uma matriz `float64` de 2.400.000 bytes, aproximadamente 2,4 MB, sem contar estruturas auxiliares, bibliotecas e interface. O painel mede o tempo real do motor entre o sorteio e o cálculo dos preços.

### 6. Percentis

$$P_k=Q_{k/100}(P_{1,T},\ldots,P_{N,T}),\qquad k\in\{5,20,50,80,95\}$$

$T$ é o horizonte, $N$ é o número de trajetórias e $Q$ é o quantil empírico, calculado pelo NumPy com interpolação linear. O P50 é a mediana. O intervalo P5–P95 representa os 90% centrais da distribuição simulada, aproximadamente. No gráfico de trajetórias, os limites e a mediana são recalculados para cada dia com todas as trajetórias. A faixa é pontual por dia, e sua cobertura simultânea ao longo de uma trajetória pode ser menor.

### 7. Probabilidade empírica

$$\widehat{\Pr}(A)=\frac{1}{N}\sum_{j=1}^N\mathbf{1}\{P_{j,T}\in A\}$$

$A$ é o conjunto de preços que satisfazem o evento. A função indicadora vale 1 quando o evento ocorre e 0 nos demais casos. Os eventos de alta, queda e igualdade em relação a $P_0$ particionam os resultados, somando 100% antes do arredondamento. A alta superior a 10% usa $P_{j,T}>1{,}10P_0$ e a queda superior a 10% usa $P_{j,T}<0{,}90P_0$. A probabilidade do preço-alvo usa $P_{j,T}\geq\text{alvo}$ no último dia, independentemente de preços alcançados durante o horizonte.

## Interpretação dos cenários

| Cenário | Regra para o preço final | Proporção aproximada |
| --- | --- | --- |
| Pessimista | Abaixo de P20 | 20% |
| Intermediário | Entre P20 e P80, inclusive | 60% |
| Otimista | Acima de P80 | 20% |

Os rótulos descrevem posições relativas dentro da distribuição. As proporções 20/60/20 são definidas pelos quantis e podem variar por empates. A chance de valorização ou desvalorização vem da comparação de cada resultado com $P_0$, que pode estar em qualquer um dos três cenários. A tabela calcula quantidade, mínimo e máximo observados, média, mediana e retorno simples médio $\overline{P_T}/P_0-1$ de cada grupo. O gráfico exibe até 100 trajetórias, selecionadas em posições espaçadas da distribuição de cada cenário. As estatísticas e os histogramas de preços finais usam todos os resultados.

Com o CSV incluído e os parâmetros padrão, o preço de referência é US$ 43.018,34. A simulação de 30 dias produz mediana de US$ 40.494,00 e intervalo central de US$ 32.419,70 a US$ 50.900,55. Das 10.000 trajetórias, 3.274 (32,74%) terminam acima da referência. As três classes contêm 2.000, 6.000 e 2.000 resultados, respectivamente.

## Lei dos Grandes Números e convergência

Sob as hipóteses do modelo, as médias amostrais dos preços e dos indicadores tendem a seus valores esperados quando $N$ cresce. Para um evento de probabilidade $p$, o desvio padrão da estimativa empírica é $\sqrt{p(1-p)/N}$. O tamanho amostral afeta o erro de Monte Carlo, e as estimativas de uma execução podem oscilar à medida que se acrescentam sorteios.

Abra **Convergência estatística** para comparar 100, 1.000 e 10.000 trajetórias. Os três resultados usam os mesmos parâmetros, horizonte e semente aleatória. Usando as primeiras trajetórias da maior amostra, a comparação mostra o efeito da quantidade de sorteios sobre preço médio, mediana, intervalo central e proporção de altas.

## Validação histórica e limitações

Em **Validação histórica**, a data de corte fica um horizonte antes do último fechamento disponível. A mesma quantidade de retornos é calibrada com fechamentos até o corte. O motor parte do preço daquele dia e compara a faixa projetada com o preço real do horizonte, que fica reservado à avaliação. O painel informa a data de corte, o preço observado, a mediana projetada, a faixa P5–P95 e a proporção de resultados simulados até o preço observado. Uma comparação isolada ilustra o procedimento, enquanto uma estimativa de cobertura exigiria muitos cortes.

No exemplo padrão, o corte foi 05/11/2026 e o fechamento observado em 05/12/2026 foi US$ 43.018,34. A faixa projetada no corte foi de US$ 60.153,48 a US$ 91.537,71. Esse resultado observado ficou abaixo da faixa, mesmo sob uma projeção que cobria aproximadamente 90% dos preços simulados.

O modelo supõe retornos logarítmicos diários independentes, normais e com média e volatilidade fixas na projeção. Os retornos de mercado podem ter caudas mais pesadas, assimetria, choques e períodos de volatilidade agrupada. Um histórico diferente pode alterar substancialmente o ajuste. Os percentis capturam a incerteza da simulação sob os parâmetros estimados. A incerteza desses parâmetros e as mudanças de regime ficam fora do modelo. A projeção tem finalidade acadêmica e seus intervalos são cenários condicionais, sem garantia de desempenho futuro.

## Verificação e estrutura

Os testes cobrem os cálculos amostrais, a recorrência de preços, a reprodutibilidade, os limites dos cenários, o tratamento de dados, as contagens dos gráficos e o isolamento da calibração histórica. Execute:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

| Arquivo | Responsabilidade |
| --- | --- |
| `app.py` | Interface Streamlit, controles e explicações com valores calculados |
| `monte_carlo/simulation.py` | Motor vetorizado, seleção para exibição e validação histórica |
| `monte_carlo/statistics.py` | Estatísticas amostrais, percentis, cenários e eventos |
| `monte_carlo/market_data.py` | Consulta, limpeza e backup dos dados |
| `monte_carlo/charts.py` | Quatro gráficos interativos em Plotly |
| `.streamlit/dashboard.css` | Estilos do painel |
| `data/btc_usd_daily.csv` | Fechamentos reais e metadados de coleta |
| `tests/test_simulator.py` | Testes do motor, dos dados e dos gráficos |
| `requirements.txt` | Dependências da aplicação |

Os módulos ficam no pacote `monte_carlo` para evitar que `statistics.py` oculte o módulo homônimo da biblioteca padrão do Python.

## Conclusão

O simulador conecta uma série de preços reais aos retornos históricos, à estimação amostral e a distribuições de resultados geradas por sorteio. A comparação entre tamanhos amostrais mostra a redução do erro de Monte Carlo, enquanto a validação histórica ajuda a discutir a influência das hipóteses sobre a capacidade de projeção.
