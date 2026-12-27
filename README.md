# Deep Learning-Driven CVaR Portfolio Optimization & Empirical Backtesting
### A Rigorous Quantitative Finance & Machine Learning Framework on the Colombo Stock Exchange (CSE)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](https://www.python.org/)
[![Optimization: CVXPY / SciPy](https://img.shields.io/badge/Optimization-Rockafellar--Uryasev%20CVaR-orange.svg)](https://www.cvxpy.org/)
[![Status: Complete & Validated](https://img.shields.io/badge/Governance%20Audit-26%2F26%20Checks%20PASS-success.svg)]()

---

## 1. Executive Summary & Research Overview

This repository presents an end-to-end, publication-grade quantitative investment system that bridges **deep sequence forecasting (LSTM networks)** with **convex tail-risk portfolio optimization (Conditional Value-at-Risk / CVaR)** and **statutory market-friction backtesting** on 21 liquid equities from the Colombo Stock Exchange (CSE).

The primary research objective is to investigate whether predictive deep-learning return distributions can be effectively combined with coherent risk measures to generate persistent economic and statistical alpha across distinct macroeconomic regimes, while strictly accounting for real-world exchange trading tariffs.

### Key Empirical Findings
* **Market Up (Bull) Regime**: The CVaR-optimized strategy delivered a **+13.27% Net Realized Return** (**+17.66% Gross**), decisively outperforming the **ASPI (+11.12%)**, **Equal-Weight 1/N (+9.25%)**, and **S&P SL20 (+8.49%)**, while cutting peak crash risk (**Maximum Drawdown -6.04%** vs **-9.64%** for S&P SL20).
* **Market Down (Bear) Regime**: The CVaR strategy preserved capital with a **-1.57% Net Return** (**+0.15% Gross**), heavily outperforming the broad market crash (**ASPI -5.36%**, **Equal-Weight -5.22%**, **S&P SL20 -3.60%**) and saving over **Rs. 38,000+** of endowment wealth. In gross terms, the LSTM return forecast achieved **statistically significant alpha over the ASPI ($t = +2.12, p = 0.0374 < 0.05$)**.

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    subgraph Data["1. Data Ingestion & Preprocessing (dataset/)"]
        D1["21 CSE Equities Daily Bars (2012-2026)"]
        D2["Official Benchmark Feeds (ASPI & S&P SL20)"]
        D3["Statutory CSE Tariff Schedule (112 bps / 61.25 bps)"]
    end

    subgraph ML["2. Predictive Modeling (model selection/)"]
        M1["Model Candidate Comparison: Linear Regression, SVR, GRU, LSTM"]
        M2["Winner: Stacked LSTM Neural Network"]
        M3["Daily Price Forecasts converted to Return Vectors: r̂_i,t = (P̂_t+1 - P_t) / P_t"]
    end

    subgraph Optimization["3. CVaR Portfolio Optimization (Part 2)"]
        O1["Temporal Boundary Partitioning: Calibration vs Quarantined OOS"]
        O2["45-Combination Parameter Grid Search (α × λ × K)"]
        O3["Rockafellar-Uryasev LP: Maximize Return - λ·CVaR_α"]
        O4["Argmax Parameter Selection: α*=0.90, λ*=0.1, K*=504"]
        O5["Long-Only (w_i ≥ 0), Budget (Σw_i=1), Max Asset Cap (w_i ≤ 0.20)"]
        O6["12-Point Governance Unit Audit (100% PASS)"]
    end

    subgraph Backtest["4. Realistic Microstructure Backtesting (Part 3)"]
        B1["Dynamic Multi-Period Wealth Trajectory (Rs. 1,000,000 Initial Capital)"]
        B2["CSE Sliding-Scale Transaction Friction Deductions"]
        B3["Benchmark Tracking: ASPI, S&P SL20, Natural-Drift 1/N, Cash Rf=8.5%"]
        B4["Multi-Parameter Sensitivity Analysis: 5 Rf Rates × 5 Fee Tiers"]
        B5["Paired Student's t-Tests & p-Value Statistical Significance Audits"]
        B6["14-Point Governance Unit Audit (100% PASS)"]
    end

    Data --> ML --> Optimization --> Backtest
```

---

## 3. Dataset & Universe Specifications

* **Market Universe**: 21 high-liquidity common equities listed on the Colombo Stock Exchange spanning diversified sectors (Banking, Manufacturing, Telecommunications, Conglomerates, Food & Beverage).
* **Macro Benchmarks**:
  * **ASPI**: All Share Price Index (Broad Sri Lankan market proxy).
  * **S&P Sri Lanka 20 (S&P SL20)**: Top 20 liquid large-cap blue-chip equities.
  * **Equal-Weight ($1/N$)**: DeMiguel et al. (2009) naive allocation with natural daily buy-and-hold price drift.
  * **Risk-Free Rate ($R_f$)**: $8.50\%$ annualized baseline (Central Bank of Sri Lanka 3-month Treasury Bill rate).
* **Transaction Fee Schedule**: Ingested directly from `dataset/Transaction_Cost.xlsx`:
  > *"Transaction cost applicable for equity & debt securities given below: Equity - with effect from 28th July 2025: Transactions up to Rs. 100 Million - 1.12%; Over Rs. 100 Million - 0.6125%"*
  * **Tier 1 (Up to Rs. 100 Million):** Total Statutory Tariff = **1.1200% (112 basis points)**
  * **Tier 2 (Over Rs. 100 Million):** Reduced Statutory Tariff = **0.6125% (61.25 basis points)**

