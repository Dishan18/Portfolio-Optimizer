from pydantic import BaseModel
from typing import List, Optional


class PortfolioRequest(BaseModel):
    use_nifty50: bool = True
    extra_tickers: Optional[List[str]] = []
    n: int = 10


class StockWeight(BaseModel):
    symbol: str
    weight: float
    score: float


class PortfolioResponse(BaseModel):
    balanced_portfolio: List[StockWeight]
    top_returns: List[StockWeight]