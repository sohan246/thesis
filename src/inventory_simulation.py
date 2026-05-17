# src/inventory_simulation.py
import numpy as np
import pandas as pd


def compute_safety_stock(sigma: float, lead_time_days: int = 5, z_value: float = 1.65) -> float:
    """
    Safety Stock = Z * sigma * sqrt(lead time)
    sigma = residual standard deviation from forecasting model
    """
    return float(z_value * sigma * np.sqrt(lead_time_days))


def compute_reorder_point(avg_daily_demand: float, lead_time_days: int, safety_stock: float) -> float:
    """
    ROP = demand during lead time + safety stock
    """
    return float(avg_daily_demand * lead_time_days + safety_stock)


def simulate_inventory_policy(
    actual_demand,
    forecast_demand,
    sigma: float,
    lead_time_days: int = 5,
    z_value: float = 1.65,
    initial_inventory: float = 20000,
    order_quantity: float | None = None,
):
    """
    Simple daily inventory simulation.

    Logic:
    - inventory starts at initial_inventory
    - if inventory position <= ROP, place order
    - order arrives after lead_time_days
    - actual demand consumes inventory
    - if demand > inventory => stockout

    Returns:
      results_dict, daily_df
    """
    actual = np.array(actual_demand, dtype=float)
    forecast = np.array(forecast_demand, dtype=float)

    avg_daily_demand = float(np.mean(forecast))
    safety_stock = compute_safety_stock(sigma=sigma, lead_time_days=lead_time_days, z_value=z_value)
    reorder_point = compute_reorder_point(
        avg_daily_demand=avg_daily_demand,
        lead_time_days=lead_time_days,
        safety_stock=safety_stock,
    )

    if order_quantity is None:
        order_quantity = float(avg_daily_demand * lead_time_days * 2)

    inventory = float(initial_inventory)
    on_order = []  # list of tuples: (arrival_day, quantity)

    stockout_days = 0
    lost_sales = 0.0
    total_inventory = 0.0
    orders_placed = 0

    rows = []

    for day in range(len(actual)):
        # receive arriving orders
        arrivals_today = 0.0
        still_open = []
        for arrival_day, qty in on_order:
            if arrival_day == day:
                inventory += qty
                arrivals_today += qty
            else:
                still_open.append((arrival_day, qty))
        on_order = still_open

        demand = actual[day]
        pred = forecast[day]

        inventory_before = inventory

        # fulfill demand
        sales_fulfilled = min(inventory, demand)
        unmet = max(demand - inventory, 0.0)

        inventory -= sales_fulfilled

        if unmet > 0:
            stockout_days += 1
            lost_sales += unmet

        # inventory position = on hand + on order
        inventory_position = inventory + sum(q for _, q in on_order)

        # reorder decision
        order_placed = 0.0
        if inventory_position <= reorder_point:
            on_order.append((day + lead_time_days, order_quantity))
            order_placed = order_quantity
            orders_placed += 1

        total_inventory += inventory

        rows.append(
            {
                "Day": day + 1,
                "ActualDemand": demand,
                "ForecastDemand": pred,
                "InventoryBefore": inventory_before,
                "SalesFulfilled": sales_fulfilled,
                "UnmetDemand": unmet,
                "InventoryAfter": inventory,
                "ArrivalsToday": arrivals_today,
                "OrderPlaced": order_placed,
                "InventoryPosition": inventory_position,
                "SafetyStock": safety_stock,
                "ReorderPoint": reorder_point,
            }
        )

    avg_inventory = total_inventory / len(actual)
    service_level = float((len(actual) - stockout_days) / len(actual) * 100)

    results = {
        "AvgForecastDemand": avg_daily_demand,
        "Sigma": float(sigma),
        "SafetyStock": float(safety_stock),
        "ReorderPoint": float(reorder_point),
        "OrderQuantity": float(order_quantity),
        "OrdersPlaced": int(orders_placed),
        "StockoutDays": int(stockout_days),
        "LostSales": float(lost_sales),
        "AvgInventory": float(avg_inventory),
        "ServiceLevel(%)": float(service_level),
    }

    daily_df = pd.DataFrame(rows)
    return results, daily_df


def compare_inventory_models(model_dict, lead_time_days: int = 5, z_value: float = 1.65, initial_inventory: float = 20000):
    """
    model_dict format:
    {
        "SARIMA": {"actual": y_true, "forecast": y_pred, "sigma": sigma},
        "XGBoost": {"actual": y_true, "forecast": y_pred, "sigma": sigma},
        ...
    }

    Returns:
      summary_df, daily_results_dict
    """
    summary_rows = []
    daily_results = {}

    for model_name, payload in model_dict.items():
        results, daily_df = simulate_inventory_policy(
            actual_demand=payload["actual"],
            forecast_demand=payload["forecast"],
            sigma=payload["sigma"],
            lead_time_days=lead_time_days,
            z_value=z_value,
            initial_inventory=initial_inventory,
        )

        row = {"Model": model_name}
        row.update(results)
        summary_rows.append(row)
        daily_results[model_name] = daily_df

    summary_df = pd.DataFrame(summary_rows)
    return summary_df, daily_results