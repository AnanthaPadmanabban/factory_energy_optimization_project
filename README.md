# Factory Energy Optimizer

> **Factory Energy Load Simulator & Optimizer**  
> Delta Electronics — Power Systems & Data Science Demo

A professional Python package that demonstrates factory energy load simulation,
ML-based demand prediction, capacitor bank sizing for power factor correction,
and comprehensive energy savings reporting — built on a **plugin architecture**
for extensibility.

---

## ⚡ Features

| Feature | Description |
|---|---|
| **Synthetic Data Generation** | Realistic hourly factory power data with day/night cycles, weekend reduction, random fluctuations, and renewable energy sources (solar + wind) |
| **AI Demand Prediction** | Random Forest regressor with cyclical time features, R² scoring, and feature importance analysis |
| **Deep Learning Prediction** | LSTM and Transformer-based demand forecasting with ensemble averaging and model comparison |
| **Power Factor Correction** | Capacitor bank sizing using the power triangle (Q = P × (tan θ\_current − tan θ\_target)) |
| **RL Capacitor Controller** | Deep Q-Network (DQN) agent that learns optimal capacitor bank switching strategies through reinforcement learning |
| **PF Anomaly Detection** | Isolation Forest + Z-score analysis for detecting abnormal power factor degradation events with severity classification |
| **THD Estimation** | Total Harmonic Distortion estimation from renewable inverters and true power factor vs displacement power factor analysis |
| **TOU Cost Optimization** | Time-of-Use tariff-aware power factor correction scheduling with ROI estimation |
| **Excel Reporting** | Multi-sheet workbook with raw data, compensation details, savings summary, model comparison, RL results, and renewable generation summary |
| **Visualization** | Scatter plots, residual distributions, PF before/after, demand profiles, deep learning model comparison, RL training curves, and renewable generation charts |

---

## 🏗️ Architecture

```
energy_optimization_project/
├── FactoryEnergyOptimizer.py    ← Backward-compatible wrapper
├── config.yaml                  ← Runtime configuration (editable)
├── pyproject.toml               ← Build / dependency metadata
├── README.md
└── delta_energy_optimizer/
    ├── core/
    │   ├── plugin_base.py       ← Abstract base class (PluginBase)
    │   ├── registry.py          ← Auto-discovery & registration
    │   └── pipeline.py          ← Sequential orchestrator
    ├── plugins/
    │   ├── data_generator.py    ← Synthetic power data with renewables
    │   ├── demand_predictor.py  ← ML forecasting (scikit-learn)
    │   ├── deep_demand_predictor.py  ← LSTM + Transformer forecasting
    │   ├── power_factor_optimizer.py ← Capacitor compensation
    │   ├── rl_capacitor_controller.py ← DQN-based capacitor switching
    │   ├── pf_anomaly_detector.py    ← Anomaly detection (IF + Z-score)
    │   ├── thd_estimator.py     ← Harmonic distortion analysis
    │   ├── tou_cost_optimizer.py ← TOU tariff-aware PFC scheduling
    │   ├── visualizer.py        ← matplotlib charts
    │   └── report_generator.py  ← Excel export & summary
    ├── utils/
    │   └── logging.py           ← Centralized logging
    ├── config.py                ← YAML configuration loader
    ├── __init__.py
    └── __main__.py              ← Entry point
```

### Plugin Lifecycle

```
1. PluginRegistry.AutoDiscover()     →  Scans plugins/ for PLUGINS lists
2. Pipeline.Run([...plugin names…])  →  For each plugin:
   a. Validate(Context)              →  Pre-flight check
   b. Execute(Context)               →  Core logic
3. Context dict flows through all stages automatically
```

---

## 🚀 Quick Start

### Prerequisites

- Python **3.9+**

```bash
pip install numpy pandas matplotlib scikit-learn openpyxl pyyaml torch
```

> **Note:** PyTorch (`torch`) is optional — if not installed, the deep learning predictor and RL controller will be gracefully skipped.

### Run

```bash
# Option 1: Module execution (recommended)
python -m delta_energy_optimizer

# Option 2: Backward-compatible wrapper
python FactoryEnergyOptimizer.py
```

### Output

| File | Description |
|---|---|
| `EnergySavingsReport.xlsx` | Multi-sheet workbook (raw data, compensation, savings summary, model comparison, RL vs static, renewable summary) |
| `DemandPrediction.png` | Actual vs predicted demand + residual distribution |
| `PowerFactorOptimization.png` | PF before/after, capacitor sizing, demand profile |
| `ModelComparison.png` | R² and MAE comparison across RF, LSTM, Transformer, and Ensemble |
| `RLTraining.png` | DQN training reward curve and evaluation day performance |
| `RenewableGeneration.png` | Solar + wind generation overlay with demand and renewable penetration |

---

## ⚙️ Configuration

Edit `config.yaml` to customize parameters without touching code:

```yaml
num_rows: 1000
target_power_factor: 0.98
electricity_rate_per_kwh: 0.12
demand_charge_per_kva: 15.0

model:
  n_estimators: 200
  max_depth: 12

renewable:
  solar_capacity_kw: 200
  wind_capacity_kw: 150
  cloud_cover_factor: 0.3

deep_model:
  lstm_hidden_size: 64
  sequence_length: 24
  epochs: 50

rl_controller:
  episodes: 200
  gamma: 0.99
  capacitor_step_kvar: 50

pipeline:
  - DataGenerator
  - DemandPredictor
  - DeepDemandPredictor
  - PowerFactorOptimizer
  - RLCapacitorController
  - Visualizer
  - ReportGenerator
```

---

## 🔌 Writing a Custom Plugin

1. Create a new file in `delta_energy_optimizer/plugins/`
2. Subclass `PluginBase`:

```python
from delta_energy_optimizer.core.plugin_base import PluginBase

class MyPlugin(PluginBase):
    @property
    def Name(self) -> str:
        return "MyPlugin"

    @property
    def Version(self) -> str:
        return "1.0.0"

    def Execute(self, Context):
        # Your logic here — read/write to Context dict
        return Context

PLUGINS = [MyPlugin()]
```

3. Add `"MyPlugin"` to the `pipeline` list in `config.yaml`

---

## 🛠️ Tech Stack

- **Python 3.9+**
- **NumPy / Pandas** — data manipulation
- **scikit-learn** — Random Forest demand prediction & Isolation Forest anomaly detection
- **PyTorch** — LSTM, Transformer, and DQN models (optional)
- **Matplotlib** — visualization
- **OpenPyXL** — Excel report generation
- **PyYAML** — configuration management
