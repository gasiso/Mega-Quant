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
  <b>🇺🇸 English</b> | <a href="README.pt-BR.md">🇧🇷 Português</a>
</p>

---

> **Quantitative Python system for formal randomness auditing, empirical Brazilian parimutuel crowding econometrics (calibrated directly on official Caixa data), and combinatorial portfolio optimization for Brazil's Mega-Sena lottery — with zero pseudoscience.**

---

## 📸 Screenshots

### Anti-Crowding Portfolio Optimization (Mega da Virada)
<p align="center">
  <img src="assets/portfolio-virada.png" alt="Mega da Virada Anti-Crowding Portfolio" width="900"/>
</p>

### Formal Randomness Audit & Brazilian Econometric Crowding Model
<p align="center">
  <img src="assets/statistical-audit.png" alt="Statistical Audit and Empirical Brazilian Crowding Model" width="900"/>
</p>

### Combinatorial Covering Design (Schönheim Lower Bound)
<p align="center">
  <img src="assets/covering-wheel.png" alt="Combinatorial Covering Wheel with Schönheim Bound" width="900"/>
</p>

---

## ✨ Features

| Module | Description | Mathematical / Technical Foundation |
| :--- | :--- | :--- |
| **Multi-API Ingestion & Local DB** | Automatic syncing with Caixa's official API, ~1.5s full historical bootstrap, multi-provider fallback, and independent cross-validation. | Local-first SQLite WAL + Caixa Official, LoteriasCaixa Bulk, Guidi, LotoQuant, and LotoGestão. |
| **Formal Randomness Audit** | Rigorous hypothesis testing proving past draws cannot predict future numbers while separating random noise from real bias. | Finite-population-corrected $\chi^2$, Cramér's $V$, Shannon Entropy, Runs Test, Ljung-Box, Geometric waiting times, and 1,770 pair tests with FDR / Bonferroni. |
| **Empirical Brazilian Crowding Model** | Directly estimates Brazilian bettor popularity across all 60 numbers and $6\times 10$ ticket geometry from real official Caixa revenue and winner counts (2009–2026+). | Exponentially weighted Ridge Regression (`OOS 10-fold CV R² = 0.738`), Poisson GLM scaling on Sena winners ($p < 10^{-37}$), and conservative quick-pick (*Surpresinha*) mixture floor ($\theta = 0.25$). |
| **Portfolio Optimizer (Packing + SA)** | Eliminates cross-ticket overlap, balances exposure across the 60 numbers, and maximizes per-ticket parimutuel Expected Value. | Exact 2nd-order Inclusion-Exclusion pairwise Quadra overlap penalty, adaptive greedy construction, and 1-ball Simulated Annealing refinement. |
| **Combinatorial Covering Designs** | Builds conditional wheeling portfolios over focused number pools with exact conditional Quadra/Quina guarantee audits. | Greedy Maximum Marginal Coverage + 1-for-1 swap refinement benchmarked against the Schönheim Lower Bound $L(v, k, t)$. |
| **Monte Carlo & Ticket Checker** | Runs fast vectorized NumPy draw simulations, exact Caixa multiple-bet prize multiplication (6–20 numbers), and checks saved portfolios against official draws. | Batched NumPy matrix multiplication, exact Caixa multipliers $\binom{h}{r}\binom{m-h}{6-r}$, and CSV/JSON/TXT/Markdown exports. |

---

## 📊 Empirical Validation on Official Caixa Data

| Econometric Metric (1,993 official draws, 2009–2026) | Observed Result |
| :--- | :--- |
| **Out-of-Sample 10-Fold Cross-Validation (Quadra crowding)** | `R² = 0.7377` \| `Spearman ρ = 0.8589` \| `RMSE = 0.1536` |
| **Walk-Forward Validation (train 2009–2022 → test 2023–2026)** | `R² = 0.7353` \| `Spearman ρ = 0.8648` \| `cal_slope = 1.009` |
| **60-Ball Popularity Stability (2009–2017 vs 2018–2026)** | `Pearson r = 0.9580` \| `Spearman ρ = 0.9432` |
| **Jackpot Validation (Poisson GLM on 676 real Sena winners)** | `γ = 1.771` \| `LR χ² = 164.99` \| `p = 9.20e-38` |
| **Least-bet numbers in Brazil (best Anti-Crowding)** | `50, 40, 41, 30, 52, 31, 39, 51, 46, 60` |
| **Most over-bet numbers in Brazil (highest split risk)** | `13, 05, 07, 03, 10, 17, 09, 12, 08, 02` |

> **Scientific Epistemology:** Mega-Sena draws are independent, equiprobable physical events ($\binom{60}{6} = 50{,}063{,}860$). This system makes **zero** claim of predicting drawn numbers; its real mathematical edge comes strictly from **Game Theory (parimutuel anti-crowding)** and **Combinatorial Portfolio Optimization (diversity & overlap control)**.

---

## 🏗️ Architecture & Stack

- **Language & Runtime:** Python 3.11+
- **Scientific & Econometric Stack:** `numpy`, `scipy`
- **Networking & Storage:** `httpx`, `sqlite3` (WAL mode)
- **CLI & Testing:** `rich`, `pytest`

```text
Mega-Quant/
├── main.py                              # Direct terminal entrypoint
├── pyproject.toml                       # Package metadata and `mega-quant` CLI script
├── LICENSE                              # MIT License (2026)
├── README.md                            # Portuguese documentation (PT-BR)
├── README.pt-BR.md                         # English documentation (EN-US)
├── assets/                              # High-resolution CLI screenshots
├── src/mega_quant/
│   ├── config.py                        # Official Caixa rules (6–20 numbers, pricing & payouts)
│   ├── models.py                        # Typed domain models for draws, portfolios & audits
│   ├── data/
│   │   ├── providers.py                 # Caixa Official, LoteriasCaixa Bulk, Guidi, LotoQuant, LotoGestão
│   │   ├── repository.py                # SQLite WAL repository (draw history + saved portfolios)
│   │   └── sync.py                      # Auto-bootstrap, incremental sync & cross-validation
│   ├── analytics/
│   │   ├── descriptive.py               # Descriptive stats vs exact theoretical distributions
│   │   ├── randomness.py                # Formal randomness test suite (FDR/Bonferroni)
│   │   ├── crowding_model.py            # Empirical Brazilian crowding model (Ridge + Poisson GLM)
│   │   └── probability.py               # Exact hypergeometric, inclusion-exclusion & Poisson EV
│   ├── engine/
│   │   ├── scoring.py                   # Per-ticket empirical evaluation (Quadra/Quina/Sena)
│   │   ├── optimizer.py                 # Packing + 1-ball Simulated Annealing optimizer
│   │   ├── covering.py                  # Covering designs + Schönheim lower bound audit
│   │   ├── monte_carlo.py               # Batched vectorized NumPy Monte Carlo simulator
│   │   └── generator.py                 # Strategy orchestrator & modality auto-selection
│   ├── export/exporter.py               # CSV, JSON, TXT & Markdown quantitative reports
│   └── cli/app.py                       # Interactive Rich CLI + scriptable subcommands
└── tests/                               # 20 automated unit & integration tests (pytest)
```

---

## 🚀 Installation & Usage

The repository ships **100% clean** (no pre-populated local database or personal tickets). On first launch, Mega Quant automatically bootstraps the full official Caixa draw history in ~1.5 seconds into `data/mega_quant.db`.

### Quick Setup

```bash
git clone https://github.com/gasiso/Mega-Quant.git
cd Mega-Quant

# Using uv (recommended)
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Or standard pip
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

### Interactive Mode

```bash
.venv/bin/python main.py
# or
.venv/bin/mega-quant
```

### CLI Subcommands

```bash
# Sync official history + independent multi-source cross-validation
.venv/bin/mega-quant sync --validate

# Full statistical randomness audit + Brazilian crowding model
.venv/bin/mega-quant analyze

# Generate 10 Mega da Virada games (auto strategy) and export all formats
.venv/bin/mega-quant generate -m mega_da_virada -n 10 -s auto --export all

# Generate a 12-game combinatorial covering wheel
.venv/bin/mega-quant generate -m bolao_fechamento -n 12 -s covering_wheel --pool-size 12

# Official Caixa pricing and exact probability table (6 to 20 numbers)
.venv/bin/mega-quant table

# Check a saved portfolio against an official draw
.venv/bin/mega-quant check <PORTFOLIO_ID> <CONTEST_NUMBER>

# Run automated test suite
.venv/bin/pytest -v
```

> **Future-proofing:** if Caixa updates the base 6-number ticket price in future years (currently R\$ 6.00), simply set `MEGA_QUANT_BASE_PRICE=7.00` in your environment with zero code edits.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
