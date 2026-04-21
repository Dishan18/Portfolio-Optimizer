# Portfolio Optimizer

Quantitative portfolio optimization system for Indian equities.

## Features
- ML-based return estimation
- Covariance-based risk modeling
- Constrained portfolio optimization

## Setup

```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt

---

## **9. Create config file**

`config/config.yaml`

```yaml
symbols:
  - RELIANCE.BSE
  - TCS.BSE
  - INFY.BSE

horizon: 30
num_stocks: 10

risk_aversion: 0.1
correlation_penalty: 0.05
weight_cap: 0.2