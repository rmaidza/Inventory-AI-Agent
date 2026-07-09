# Restaurant Inventory Restock Agent

An AI agent for restaurant inventory management: it can look up sales history, check stock levels, forecast demand with a trained model, and recommend what to restock, all through natural language rather than a fixed dashboard.

![Actual vs predicted demand](results/actual_vs_predicted_chicken.png)

## What this is

Most "AI agent" demos wire an LLM up to a web search tool or a calculator. This one is built around a genuinely different pattern: **the agent uses a real trained machine learning model as one of its tools**, rather than the LLM doing all the reasoning itself. The demand forecasting is a Random Forest, not an LLM guess, the agent's job is to decide *when* to call it, combine its output with business logic (lead times, reorder thresholds), and explain the result.

## Data

The data here is **synthetic**, generated in [`data/generate_synthetic_data.py`](data/generate_synthetic_data.py) rather than pulled from a real restaurant (no such dataset was available), but it's built with realistic patterns on purpose: weekend sales spikes, a growing item (Coffee Beans), a declining item (Ice Cream), a genuinely seasonal item (Pumpkin Puree, spiking only in Oct/Nov), and a recent 3-week demand spike (Soft Drinks), so there's real signal for both the forecasting model and the agent's anomaly detection to find, not just noise.

- 18 inventory items across meat, produce, dairy, dry goods, beverages, and frozen categories
- 270 days of daily sales, plus a current stock snapshot with reorder thresholds and supplier lead times per item

## Forecasting Model

[`forecasting/train_model.py`](forecasting/train_model.py) trains a Random Forest on lag features (yesterday's sales, same-day-last-week, rolling 7/14-day averages) and day-of-week/month, the same feature-engineering approach used in the Rossmann sales project (also on this GitHub), evaluated on a genuine time-based holdout (not a random split):

| Model | MAE | RMSE |
|---|---|---|
| Naive (yesterday's value) | 7.15 | 10.08 |
| Random Forest | 5.10 | 8.98 |

The Random Forest cuts prediction error by **28.6%** over just guessing yesterday's number, a real, if modest, improvement that reflects how noisy day-to-day restaurant demand actually is.

![Feature importance](results/feature_importance.png)

## Agent Tools

Built with [LangChain's `create_agent`](https://docs.langchain.com/oss/python/langchain/agents) (the current recommended agent-construction API), backed by six tools in [`agent/tools.py`](agent/tools.py):

| Tool | What it does |
|---|---|
| `get_sales_history` | Recent sales trend for an item |
| `get_current_stock` | Current stock level vs. reorder threshold |
| `forecast_demand` | Calls the trained Random Forest to predict future demand |
| `check_restock_needed` | Combines stock + forecast + lead time into a restock recommendation |
| `list_items_needing_restock` | Scans the whole inventory for what needs ordering now |
| `flag_demand_anomalies` | Flags items with a statistically unusual recent demand shift |

Every tool function is plain, testable Python, verified directly against the real dataset (no LLM involved) before being wired into the agent. For example:

```
>>> check_restock_needed("Soft Drinks")
{'item': 'Soft Drinks', 'current_stock': 665, 'reorder_threshold': 493,
 'lead_time_days': 3, 'forecasted_demand_during_lead_time': 176.2,
 'projected_stock_at_delivery': 488.8, 'needs_restock': False, 'recommended_order_qty': 0}
```

## Running it

```bash
pip install -r requirements.txt
python data/generate_synthetic_data.py   # generates the dataset
python forecasting/train_model.py        # trains and saves the model
cp .env.example .env                     # add your ANTHROPIC_API_KEY
streamlit run app.py                     # launches the chat interface
```

**Note on the LLM layer:** the tool functions and the forecasting model are fully built, tested, and verified in this repo, that part doesn't need any API key. The agent orchestration layer (`agent/agent.py`) is built against LangChain's current `create_agent` API and its graph construction is verified to work, but actually chatting with it requires your own Anthropic (or other provider) API key, which isn't included here for obvious reasons. Once you add a key, the CLI (`python agent/agent.py`) or the Streamlit app both work end-to-end.

## Tech Stack

`Python` · `LangChain` · `scikit-learn` · `pandas` · `Streamlit`

## Future Improvements

- Add a supplier-cost optimization tool (e.g., bulk order discounts vs. holding cost tradeoffs)
- Extend the forecasting model with weather or local-event data, since restaurant demand is sensitive to both
- Add conversation memory so the agent can handle multi-turn follow-ups like "and what about last month?"
- Swap the anomaly detector's simple z-score approach for a proper changepoint detection method

## Author

Russell Maidza
