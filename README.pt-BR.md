# 🎲 Mega Quant

<div align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+"/>
  <img src="https://img.shields.io/badge/NumPy-Scientific-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/SciPy-Econometrics-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white" alt="SciPy"/>
  <img src="https://img.shields.io/badge/SQLite-Local--First-003B57?style=for-the-badge&logo=sqlite&logoColor=white" alt="SQLite"/>
  <img src="https://img.shields.io/badge/Rich-Terminal_UI-22C55E?style=for-the-badge" alt="Rich CLI"/>
  <img src="https://img.shields.io/badge/license-MIT-green?style=for-the-badge" alt="License MIT"/>
</div>

<p align="center">
  <a href="README.md">🇺🇸 English</a> | <b>🇧🇷 Português</b>
</p>

---

> **Sistema quantitativo em Python para auditoria formal de aleatoriedade, modelagem econométrica empírica de crowding (calibrada nos dados oficiais da Caixa) e otimização combinatória de carteiras da Mega-Sena — sem pseudociência.**

---

## 📸 Capturas de Tela

### Otimização de Carteira Anti-Rateio (Mega da Virada)
<p align="center">
  <img src="assets/portfolio-virada.png" alt="Carteira Mega da Virada Anti-Rateio" width="900"/>
</p>

### Auditoria Formal de Aleatoriedade & Modelo Econométrico Brasileiro
<p align="center">
  <img src="assets/statistical-audit.png" alt="Auditoria Estatística e Modelo Econométrico Brasileiro" width="900"/>
</p>

### Fechamento Combinatório (Covering Design & Limite de Schönheim)
<p align="center">
  <img src="assets/covering-wheel.png" alt="Fechamento Combinatório com Limite de Schönheim" width="900"/>
</p>

---

## ✨ Funcionalidades

| Módulo | Descrição | Fundamento Matemático / Técnico |
| :--- | :--- | :--- |
| **Ingestão Multi-API & Banco Local** | Atualização automática com a API oficial da Caixa, bootstrap histórico completo em ~1,5s, fallback multi-provedor e validação cruzada independente. | SQLite WAL local-first + Caixa Oficial, LoteriasCaixa Bulk, Guidi, LotoQuant e LotoGestão. |
| **Auditoria de Aleatoriedade** | Bateria formal provando que sorteios passados não preveem dezenas futuras e diferenciando ruído amostral de padrões reais. | $\chi^2$ corrigido p/ extração sem reposição, Cramér's $V$, Entropia de Shannon, Runs Test, Ljung-Box, Geométrica e 1.770 pares com FDR / Bonferroni. |
| **Modelo Empírico Brasileiro de Crowding** | Mede diretamente na arrecadação e nos ganhadores reais da Caixa (2009–2026+) quais dezenas e padrões do volante $6\times 10$ os brasileiros mais e menos apostam. | Regressão Ridge c/ decaimento exponencial (`OOS 10-fold CV R² = 0,738`), escala Poisson GLM na Sena ($p < 10^{-37}$) e piso conservador de *Surpresinha* ($\theta = 0{,}25$). |
| **Otimizador de Carteiras (Packing + SA)** | Elimina redundância entre cartelas, equilibra exposição nas 60 dezenas e maximiza o Valor Esperado anti-rateio jogo a jogo. | Interseção exata par-a-par de Quadra (Inclusão-Exclusão de 2ª ordem), busca gulosa adaptativa e Simulated Annealing 1-bola. |
| **Fechamentos Combinatórios (Bolão)** | Gera fechamentos condicionais sobre universos selecionados (manual ou anti-rateio) com auditoria exata de garantias de Quadra/Quina. | Greedy Maximum Marginal Coverage + refinamento por trocas 1-por-1 auditado contra o Limite Inferior de Schönheim $L(v, k, t)$. |
| **Simulação Monte Carlo & Conferidor** | Simula dezenas de milhares de sorteios independentes vetorizados, calcula prêmios múltiplos oficiais (6 a 20 dezenas) e confere carteiras salvas. | Vetorização NumPy em lotes, multiplicação oficial Caixa $\binom{h}{r}\binom{m-h}{6-r}$ e exportação em CSV, JSON, TXT e Markdown. |

---

## 📊 Validação Empírica nos Dados Oficiais da Caixa

| Indicador Econométrico (1.993 concursos, 2009–2026) | Resultado |
| :--- | :--- |
| **Validação Cruzada Out-of-Sample (10-fold CV na Quadra)** | `R² = 0.7377` \| `Spearman ρ = 0.8589` \| `RMSE = 0.1536` |
| **Validação Walk-Forward (treino 2009–2022 → teste 2023–2026)** | `R² = 0.7353` \| `Spearman ρ = 0.8648` \| `cal_slope = 1.009` |
| **Estabilidade Temporal das 60 dezenas (2009–2017 vs 2018–2026)** | `Pearson r = 0.9580` \| `Spearman ρ = 0.9432` |
| **Validação na Sena (Poisson GLM em 676 ganhadores reais)** | `γ = 1.771` \| `LR χ² = 164.99` \| `p = 9.20e-38` |
| **Dezenas menos apostadas no Brasil (melhor Anti-Rateio)** | `50, 40, 41, 30, 52, 31, 39, 51, 46, 60` |
| **Dezenas mais apostadas no Brasil (maior risco de rateio)** | `13, 05, 07, 03, 10, 17, 09, 12, 08, 02` |

> **Rigor Científico:** Sorteios da Mega-Sena são eventos físicos independentes e equiprováveis ($\binom{60}{6} = 50.063.860$). O sistema **não** alega poder preditivo sobre números sorteados; sua vantagem matemática reside exclusivamente na **Teoria dos Jogos (Anti-Rateio parimutuel)** e na **Otimização Combinatória de Carteiras (Diversidade e Cobertura)**.

---

## 🏗️ Arquitetura & Stack

- **Linguagem & Runtime:** Python 3.11+
- **Computação Científica & Econometria:** `numpy`, `scipy`
- **Rede & Persistência:** `httpx`, `sqlite3` (WAL mode)
- **Interface & Testes:** `rich`, `pytest`

```text
Mega-Quant/
├── main.py                              # Entrypoint direto do terminal
├── pyproject.toml                       # Configuração do pacote e CLI `mega-quant`
├── LICENSE                              # Licença MIT (2026)
├── README.md                            # Documentação em Português (PT-BR)
├── README.pt-BR.md                         # Documentação em Inglês (EN-US)
├── assets/                              # Capturas reais em alta resolução
├── src/mega_quant/
│   ├── config.py                        # Regras vigentes Caixa (6–20 dezenas, preços e rateios)
│   ├── models.py                        # Modelos tipados de concursos, carteiras e auditorias
│   ├── data/
│   │   ├── providers.py                 # Caixa Oficial, LoteriasCaixa Bulk, Guidi, LotoQuant, LotoGestão
│   │   ├── repository.py                # Repositório SQLite WAL (base histórica + carteiras)
│   │   └── sync.py                      # Bootstrap automático, sync incremental e validação cruzada
│   ├── analytics/
│   │   ├── descriptive.py               # Estatística descritiva vs distribuições teóricas exatas
│   │   ├── randomness.py                # Bateria formal de testes de aleatoriedade (FDR/Bonferroni)
│   │   ├── crowding_model.py            # Modelo econométrico brasileiro (Ridge + Poisson GLM)
│   │   └── probability.py               # Hipergeométrica, inclusão-exclusão exata e EV Poisson
│   ├── engine/
│   │   ├── scoring.py                   # Avaliação individual com multiplicadores (Quadra/Quina/Sena)
│   │   ├── optimizer.py                 # Packing + Simulated Annealing 1-bola
│   │   ├── covering.py                  # Fechamentos combinatórios + limite de Schönheim
│   │   ├── monte_carlo.py               # Simulação vetorizada em lotes NumPy
│   │   └── generator.py                 # Orquestrador de estratégias e seleção automática
│   ├── export/exporter.py               # Exportação CSV, JSON, TXT e relatório Markdown
│   └── cli/app.py                       # Interface interativa Rich + subcomandos CLI
└── tests/                               # Suíte automatizada com 20 testes (pytest)
```

---

## 🚀 Instalação & Uso

O repositório sobe **100% zerado** (sem banco de dados pré-populado nem jogos pessoais). Na primeira execução, o Mega Quant baixa e sincroniza automaticamente todos os concursos oficiais da Caixa em ~1,5 segundo e cria a base local em `data/mega_quant.db`.

### Setup rápido

```bash
git clone https://github.com/gasiso/Mega-Quant.git
cd Mega-Quant

# Usando uv (recomendado)
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Ou com pip padrão
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

### Modo Interativo

```bash
.venv/bin/python main.py
# ou
.venv/bin/mega-quant
```

### Subcomandos CLI

```bash
# Sincronizar histórico oficial + validação cruzada multi-fonte
.venv/bin/mega-quant sync --validate

# Auditoria estatística completa + modelo econométrico brasileiro
.venv/bin/mega-quant analyze

# Gerar 10 jogos para Mega da Virada (estratégia automática) e exportar tudo
.venv/bin/mega-quant generate -m mega_da_virada -n 10 -s auto --export all

# Gerar fechamento combinatório de 12 jogos (Bolão)
.venv/bin/mega-quant generate -m bolao_fechamento -n 12 -s covering_wheel --pool-size 12

# Tabela oficial de preços e probabilidades (6 a 20 dezenas)
.venv/bin/mega-quant table

# Conferir carteira salva contra um concurso oficial
.venv/bin/mega-quant check <PORTFOLIO_ID> <CONCURSO>

# Executar testes automatizados
.venv/bin/pytest -v
```

> **Dica de longevidade:** caso a Caixa reajuste o valor da aposta simples no futuro (atualmente R\$ 6,00), basta definir `MEGA_QUANT_BASE_PRICE=7.00` no ambiente sem alterar código.

---

## 📄 Licença

Este projeto está licenciado sob a **Licença MIT** — consulte o arquivo [LICENSE](LICENSE) para detalhes.
