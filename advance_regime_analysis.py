# Enhanced version that includes advanced analysis directly

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import jarque_bera, shapiro
import yfinance as yf
import warnings
warnings.filterwarnings('ignore')

class EnhancedOptionsAnalyzer:
    """
    Enhanced options analyzer with built-in advanced analysis
    """
    
    def __init__(self, data=None, ticker="", price_column='Close'):
        self.data = data
        self.ticker = ticker
        self.price_column = price_column
        self.returns_data = {}
        self.analysis_results = {}
        self.advanced_results = {}
        
    def fetch_yahoo_data(self, ticker, start_date=None, end_date=None, period="2y"):
        """Fetch data from Yahoo Finance"""
        try:
            print(f"Fetching data for {ticker}...")
            
            if start_date and end_date:
                data = yf.download(ticker, start=start_date, end=end_date, progress=False)
            else:
                data = yf.download(ticker, period=period, progress=False)
            
            if data.empty:
                raise ValueError(f"No data found for ticker {ticker}")
            
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.droplevel(1)
            
            self.data = data
            self.ticker = ticker
            self.price_column = 'Close'
            self.returns_data = {}
            self.analysis_results = {}
            
            print(f"✓ Data fetched for {ticker}")
            print(f"  Date range: {data.index[0].date()} to {data.index[-1].date()}")
            print(f"  Total observations: {len(data)}")
            print(f"  Current price: ${data['Close'].iloc[-1]:.2f}")
            
            return data
            
        except Exception as e:
            print(f"Error fetching data for {ticker}: {e}")
            return None
    
    def calculate_returns(self):
        """Calculate returns for all timeframes"""
        if self.data is None:
            raise ValueError("No data loaded")
        
        prices = self.data[self.price_column]
        
        # Calculate returns
        daily_simple = prices.pct_change().dropna()
        daily_log = np.log(prices / prices.shift(1)).dropna()
        
        weekly_prices = prices.resample('W').last()
        weekly_simple = weekly_prices.pct_change().dropna()
        weekly_log = np.log(weekly_prices / weekly_prices.shift(1)).dropna()
        
        monthly_prices = prices.resample('M').last()
        monthly_simple = monthly_prices.pct_change().dropna()
        monthly_log = np.log(monthly_prices / monthly_prices.shift(1)).dropna()
        
        self.returns_data = {
            'daily': {'simple': daily_simple, 'log': daily_log},
            'weekly': {'simple': weekly_simple, 'log': weekly_log},
            'monthly': {'simple': monthly_simple, 'log': monthly_log}
        }
        
        print(f"✓ Returns calculated for {self.ticker}")
        
    def analyze_distributions(self):
        """Basic distribution analysis"""
        if not self.returns_data:
            self.calculate_returns()
        
        results = {}
        
        for timeframe in ['daily', 'weekly', 'monthly']:
            timeframe_results = {}
            
            for return_type in ['simple', 'log']:
                returns = self.returns_data[timeframe][return_type]
                
                stats_dict = {
                    'mean': returns.mean(),
                    'std': returns.std(),
                    'skewness': stats.skew(returns),
                    'kurtosis': stats.kurtosis(returns),
                    'min': returns.min(),
                    'max': returns.max(),
                    'count': len(returns)
                }
                
                # Percentiles
                percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
                for p in percentiles:
                    stats_dict[f'p{p}'] = np.percentile(returns, p)
                
                # Normality tests
                if len(returns) > 3:
                    try:
                        jb_stat, jb_pvalue = jarque_bera(returns)
                        stats_dict.update({
                            'jarque_bera_stat': jb_stat,
                            'jarque_bera_pvalue': jb_pvalue,
                            'is_normal_jb': jb_pvalue > 0.05
                        })
                    except:
                        stats_dict['jarque_bera_pvalue'] = np.nan
                        stats_dict['is_normal_jb'] = False
                
                # Volatility
                annualization_factor = {'daily': 252, 'weekly': 52, 'monthly': 12}[timeframe]
                stats_dict['annualized_volatility'] = returns.std() * np.sqrt(annualization_factor)
                
                timeframe_results[return_type] = stats_dict
            
            results[timeframe] = timeframe_results
        
        self.analysis_results = results
        print(f"✓ Distribution analysis completed")
        
    def calculate_var_and_display(self, confidence_levels=[0.90, 0.95, 0.99]):
        """Calculate and DISPLAY VaR metrics properly"""
        if not self.analysis_results:
            self.analyze_distributions()
        
        daily_returns = self.returns_data['daily']['log']
        current_price = self.data[self.price_column].iloc[-1]
        
        print(f"\n{'-'*60}")
        print("VALUE AT RISK (VaR) & EXPECTED SHORTFALL ANALYSIS")
        print(f"{'-'*60}")
        
        print("Confidence | VaR (Daily %) | VaR ($ Amount) | Expected Shortfall (%)")
        print("-" * 65)
        
        var_results = {}
        
        for conf in confidence_levels:
            alpha = 1 - conf
            var_daily = np.percentile(daily_returns, alpha * 100)
            var_dollar = abs(var_daily * current_price)
            
            # Expected Shortfall
            tail_returns = daily_returns[daily_returns <= var_daily]
            es_daily = tail_returns.mean() if len(tail_returns) > 0 else var_daily
            
            var_results[f'VaR_{int(conf*100)}'] = {
                'var_pct': var_daily,
                'var_dollar': var_dollar,
                'es_pct': es_daily
            }
            
            print(f"{conf*100:9.0f}% | {var_daily*100:11.2f}% | ${var_dollar:11,.0f} | {es_daily*100:17.2f}%")
        
        self.var_results = var_results
        return var_results
        
    def advanced_regime_analysis(self):
        """Advanced market regime detection"""
        daily_returns = self.returns_data['daily']['log']
        
        print(f"\n{'-'*60}")
        print("ADVANCED MARKET REGIME ANALYSIS")
        print(f"{'-'*60}")
        
        # Volatility regime
        rolling_vol = daily_returns.rolling(20).std() * np.sqrt(252) * 100
        current_vol = rolling_vol.iloc[-1]
        vol_percentile = (current_vol - rolling_vol.min()) / (rolling_vol.max() - rolling_vol.min())
        
        if vol_percentile > 0.75:
            vol_regime = "HIGH VOLATILITY"
            strategy_rec = "Reduce position sizes, consider long volatility plays"
        elif vol_percentile < 0.25:
            vol_regime = "LOW VOLATILITY"
            strategy_rec = "Increase position sizes, favorable for selling premium"
        else:
            vol_regime = "NORMAL VOLATILITY"
            strategy_rec = "Standard position sizing appropriate"
        
        print(f"Volatility Regime: {vol_regime}")
        print(f"Current Vol: {current_vol:.1f}% (percentile: {vol_percentile:.0%})")
        print(f"Strategy Implication: {strategy_rec}")
        
        # Trend analysis
        returns_20d = daily_returns.rolling(20).sum()
        current_momentum = returns_20d.iloc[-1]
        
        if current_momentum > 0.02:
            trend = "STRONG UPTREND"
        elif current_momentum < -0.02:
            trend = "STRONG DOWNTREND"
        else:
            trend = "SIDEWAYS/RANGE-BOUND"
        
        print(f"\nTrend Analysis: {trend}")
        print(f"20-day momentum: {current_momentum*100:.2f}%")
        
        # Store results
        self.advanced_results['regime'] = {
            'volatility': vol_regime,
            'vol_percentile': vol_percentile,
            'trend': trend,
            'momentum': current_momentum
        }
        
        return self.advanced_results['regime']
    
    def generate_enhanced_recommendations(self):
        """Generate recommendations with advanced adjustments"""
        if not self.advanced_results:
            self.advanced_regime_analysis()
        
        print(f"\n{'-'*60}")
        print("ENHANCED STRATEGY RECOMMENDATIONS")
        print(f"{'-'*60}")
        
        current_price = self.data[self.price_column].iloc[-1]
        daily_vol = self.analysis_results['daily']['log']['std']
        regime = self.advanced_results['regime']
        
        # Adjust probability targets based on regime
        base_targets = [0.70, 0.80, 0.85]
        
        print("Regime-Adjusted Probability Targets:")
        print("Base | Adjusted | Reasoning")
        print("-" * 35)
        
        for base_prob in base_targets:
            if regime['vol_percentile'] > 0.75:
                adjusted_prob = max(0.60, base_prob - 0.05)  # More conservative in high vol
                reason = "High vol environment"
            elif regime['vol_percentile'] < 0.25:
                adjusted_prob = min(0.90, base_prob + 0.05)  # More aggressive in low vol
                reason = "Low vol environment"
            else:
                adjusted_prob = base_prob
                reason = "Normal conditions"
            
            print(f"{base_prob:.0%} | {adjusted_prob:8.0%} | {reason}")
        
        # Generate concrete recommendations
        print(f"\nCONCRETE TRADING RECOMMENDATIONS:")
        print(f"Current Price: ${current_price:.2f}")
        
        for dte in [30, 45]:
            expected_move = daily_vol * np.sqrt(dte) * current_price
            
            print(f"\n{dte}-Day Strategy:")
            print(f"  Expected Move: ±${expected_move:.0f} ({expected_move/current_price*100:.1f}%)")
            
            # Regime-specific strategy
            if regime['volatility'] == "HIGH VOLATILITY":
                strategy = f"CONSERVATIVE: Narrow spreads, ${current_price*0.997:.0f}-${current_price*1.003:.0f}"
            elif regime['volatility'] == "LOW VOLATILITY":
                strategy = f"AGGRESSIVE: Wide spreads, ${current_price*0.992:.0f}-${current_price*1.008:.0f}"
            else:
                strategy = f"STANDARD: Moderate spreads, ${current_price*0.995:.0f}-${current_price*1.005:.0f}"
            
            print(f"  {strategy}")
    
    def complete_analysis(self):
        """Run complete analysis pipeline"""
        self.calculate_returns()
        self.analyze_distributions()
        
        # Basic summary
        self.create_basic_summary()
        
        # Advanced analysis
        self.calculate_var_and_display()
        self.advanced_regime_analysis()
        self.generate_enhanced_recommendations()
        
        print(f"\n{'='*80}")
        print("ANALYSIS COMPLETE - ALL FEATURES UTILIZED")
        print(f"{'='*80}")
        
    def create_basic_summary(self):
        """Create basic summary report"""
        current_price = self.data[self.price_column].iloc[-1]
        
        print(f"\n{'='*60}")
        print(f"BASIC ANALYSIS SUMMARY: {self.ticker}")
        print(f"{'='*60}")
        print(f"Current Price: ${current_price:.2f}")
        print(f"Analysis Period: {self.data.index[0].date()} to {self.data.index[-1].date()}")
        
        for timeframe in ['daily', 'weekly', 'monthly']:
            stats = self.analysis_results[timeframe]['log']
            print(f"\n{timeframe.upper()} RETURNS:")
            print(f"  Mean: {stats['mean']*100:.3f}% | Std: {stats['std']*100:.2f}%")
            print(f"  Skew: {stats['skewness']:.3f} | Kurtosis: {stats['kurtosis']:.3f}")
            print(f"  Ann. Vol: {stats['annualized_volatility']*100:.1f}%")
            
            if 'is_normal_jb' in stats:
                normality = "Normal" if stats['is_normal_jb'] else "Non-Normal"
                print(f"  Distribution: {normality}")

def enhanced_quick_analysis(ticker, start_date=None, end_date=None, period="2y"):
    """Enhanced quick analysis with all features"""
    
    # Handle common ticker names
    common_tickers = {
        'DAX': '^GDAXI', 'S&P500': '^GSPC', 'NASDAQ': '^IXIC',
        'APPLE': 'AAPL', 'TESLA': 'TSLA', 'SPY': 'SPY'
    }
    
    if ticker.upper() in common_tickers:
        yahoo_ticker = common_tickers[ticker.upper()]
    else:
        yahoo_ticker = ticker
    
    # Create enhanced analyzer
    analyzer = EnhancedOptionsAnalyzer()
    data = analyzer.fetch_yahoo_data(yahoo_ticker, start_date, end_date, period)
    
    if data is None:
        return None
    
    # Run complete analysis
    analyzer.complete_analysis()
    
    return analyzer

# Example usage
if __name__ == "__main__":
    print("Enhanced Options Analysis Framework")
    print("Now with integrated advanced features!")
    print("="*50)
    
    # Run enhanced analysis
    analyzer = enhanced_quick_analysis('DAX', period='5y')
    
    print("""
    
    ✓ All features now integrated:
      - Basic statistical analysis
      - VaR/ES properly displayed  
      - Market regime detection
      - Enhanced recommendations
      - Single function call!
    """)