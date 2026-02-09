# Portfolio Analysis

A Streamlit app to compare your investment portfolio performance against the S&P 500.

## Features

- 📊 **Custom Portfolio** — Enter any stock tickers (comma-separated)
- ⚖️ **Flexible Weights** — Set custom allocation weights for each asset
- 📅 **Date Range** — Choose your analysis start date
- 📈 **Performance Chart** — Interactive cumulative returns comparison
- 💰 **S&P 500 Benchmark** — See how your portfolio stacks up

## How to Use

1. Enter your stock tickers (e.g., `AAPL, MSFT, GOOGL`)
2. Set weights for each asset (must sum to 1)
3. Pick a start date
4. View your portfolio vs S&P 500 performance

## Run Locally

```bash
# Clone the repo
git clone https://github.com/meharpalbasi/Portfolio-Analysis.git
cd Portfolio-Analysis

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## Tech Stack

- **Framework:** Streamlit
- **Data:** yfinance (Yahoo Finance API)
- **Analysis:** pandas, NumPy
- **Visualization:** Matplotlib

## License

MIT
