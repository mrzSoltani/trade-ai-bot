def risk_adjusted_reward(realized_pnl: float, transaction_cost: float, slippage_cost: float, drawdown: float, overtrading: float, holding_risk: float) -> float:
    return realized_pnl - transaction_cost - slippage_cost - drawdown - overtrading - holding_risk

