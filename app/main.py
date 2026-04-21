from fastapi import FastAPI
from app.schemas import PortfolioRequest, PortfolioResponse
from app.service import get_portfolio
app = FastAPI(title="Portfolio Optimizer API")

@app.get("/")
def root():
    return {"message": "Portfolio Optimizer Running"}

@app.post("/portfolio", response_model=PortfolioResponse)
def generate_portfolio(req: PortfolioRequest):
    result = get_portfolio(
        use_nifty50=req.use_nifty50,
        extra_tickers=req.extra_tickers,
        n = req.n
    )
    return result