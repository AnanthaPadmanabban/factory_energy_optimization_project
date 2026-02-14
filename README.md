# Delta Energy Optimizer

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
| **Synthetic Data Generation** | Realistic hourly factory power data with day/night cycles, weekend reduction, and random fluctuations |
| **AI Demand Prediction** | Random Forest regressor with cyclical time features, R² scoring, and feature importance analysis |
| **Power Factor Correction** | Capacitor bank sizing using the power triangle (Q = P × (tan θ\_current − tan θ\_target)) |
| **Excel Reporting** | Multi-sheet workbook with raw data, compensation details, and savings summary |
| **Visualization** | Scatter plots, residual distributions, PF before/after, and demand profile charts |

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
    │   ├── data_generator.py    ← Synthetic power data
    │   ├── demand_predictor.py  ← ML forecasting (scikit-learn)
    │   ├── power_factor_optimizer.py  ← Capacitor compensation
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
pip install numpy pandas matplotlib scikit-learn openpyxl pyyaml
```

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
| `EnergySavingsReport.xlsx` | 3-sheet workbook (raw data, compensation, savings summary) |
| `DemandPrediction.png` | Actual vs predicted demand + residual distribution |
| `PowerFactorOptimization.png` | PF before/after, capacitor sizing, demand profile |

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

pipeline:
  - DataGenerator
  - DemandPredictor
  - PowerFactorOptimizer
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
- **scikit-learn** — Random Forest demand prediction
- **Matplotlib** — visualization
- **OpenPyXL** — Excel report generation
- **PyYAML** — configuration management
