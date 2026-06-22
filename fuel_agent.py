#!/usr/bin/env python3
"""
Fuel Price Forecasting AI Agent
Uses OpenAI GPT-4o with web search to fetch real-time fuel prices
and predict/forecast future price trends.
"""

import os
import json
import re
from datetime import datetime
from openai import OpenAI

# ── Config ─────────────────────────────────────────────────────────────────────

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = "gpt-4o"

SYSTEM_PROMPT = """You are a fuel price forecasting agent. Your job is to:

1. Search the web for the most current fuel prices (petrol/diesel/LPG/kerosene)
   in the region the user specifies.
2. Identify recent price trends (past 1–3 months), key drivers (crude oil, taxes,
   supply disruptions, currency, geopolitical events).
3. Produce a structured short-term price forecast (1 week, 1 month, 3 months)
   with:
   - A predicted price range (low / base / high scenario)
   - Confidence level: Low / Medium / High
   - Key risks that could push prices higher or lower

Always cite the sources you found via web search.
Format your final response with clear sections:
  📍 Current Prices
  📈 Recent Trend
  🔍 Key Drivers
  🔮 Forecast (1W / 1M / 3M)
  ⚠️  Key Risks
  📚 Sources
"""

# ── Agent core ─────────────────────────────────────────────────────────────────

def run_forecast(region: str, fuel_type: str, client: OpenAI) -> str:
    """Run the forecasting agent for a given region and fuel type."""

    user_message = (
        f"Search for current {fuel_type} fuel prices in {region}. "
        f"Analyse the recent trend and forecast prices for the next week, "
        f"month, and 3 months. Today's date is {datetime.now().strftime('%d %B %Y')}."
    )

    print(f"\n🔍 Searching for {fuel_type} prices in {region}...\n")

    response = client.responses.create(
        model=MODEL,
        tools=[{"type": "web_search_preview"}],
        instructions=SYSTEM_PROMPT,
        input=user_message,
    )

    # Extract the text output
    for block in response.output:
        if block.type == "message":
            for content in block.content:
                if content.type == "output_text":
                    return content.text

    return "No forecast could be generated."


def save_report(region: str, fuel_type: str, report: str) -> str:
    """Save the forecast report to a timestamped text file."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_region = re.sub(r"[^a-zA-Z0-9]+", "_", region).strip("_")
    filename = f"fuel_forecast_{safe_region}_{fuel_type}_{ts}.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"FUEL PRICE FORECAST REPORT\n")
        f.write(f"Generated: {datetime.now().strftime('%d %B %Y %H:%M')}\n")
        f.write(f"Region: {region} | Fuel: {fuel_type}\n")
        f.write("=" * 60 + "\n\n")
        f.write(report)
    return filename


# ── CLI ────────────────────────────────────────────────────────────────────────

def print_banner():
    print("=" * 60)
    print("  ⛽  Fuel Price Forecasting Agent")
    print("  Powered by OpenAI GPT-4o + Web Search")
    print("=" * 60)


def get_api_key() -> str:
    key = OPENAI_API_KEY
    if not key:
        key = input("\n🔑 Enter your OpenAI API key: ").strip()
    if not key:
        raise ValueError("No API key provided. Set OPENAI_API_KEY or enter it at the prompt.")
    return key


FUEL_TYPES = {
    "1": "petrol (unleaded 95)",
    "2": "diesel",
    "3": "LPG",
    "4": "kerosene / jet fuel",
    "5": "all major fuel types",
}


def pick_fuel_type() -> str:
    print("\nSelect fuel type:")
    for k, v in FUEL_TYPES.items():
        print(f"  {k}. {v.capitalize()}")
    choice = input("\nChoice [1-5, default 1]: ").strip() or "1"
    return FUEL_TYPES.get(choice, FUEL_TYPES["1"])


def main():
    print_banner()

    api_key = get_api_key()
    client = OpenAI(api_key=api_key)

    while True:
        print("\n" + "─" * 60)
        region = input("📍 Enter region / country (e.g. France, Nigeria, California): ").strip()
        if not region:
            print("Region cannot be empty. Please try again.")
            continue

        fuel_type = pick_fuel_type()

        report = run_forecast(region, fuel_type, client)

        print("\n" + "═" * 60)
        print(report)
        print("═" * 60)

        save = input("\n💾 Save report to file? [y/N]: ").strip().lower()
        if save == "y":
            fname = save_report(region, fuel_type, report)
            print(f"✅ Report saved to: {fname}")

        again = input("\n🔄 Run another forecast? [y/N]: ").strip().lower()
        if again != "y":
            print("\nGoodbye! ⛽\n")
            break


if __name__ == "__main__":
    main()
