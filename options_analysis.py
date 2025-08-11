import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import jarque_bera, shapiro, kstest
from arch import arch_model
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class OptionsQuantAnalyzer:
    """
    Comprehensive quantitative analysis framework for options strategies
    focusing on return distributions and probability-based recommendations
    """
    
    def __init__(self, data=None, ticker="", price_column='Close'):
        """
        Initialize the analyzer
        
        Parameters:
        -----------
        data : pd.DataFrame
            Price data with DatetimeIndex
        ticker : str
            Ticker symbol for labeling
        price_column : str
            Column name containing price data
        """
        self.data = data
        self.ticker = ticker
        self.price_column = price_column
        self.returns_data = {}
        self.analysis_results = {}
        
    def load_data(self, data, ticker="", price_column='Close'):
        """Load new data into the analyzer"""
        self.data = data.copy()
        self.ticker = ticker
        self.price_column = price_column
        self.returns_data = {}
        self.analysis_results = {}
    
    def fetch_yahoo_data(self, ticker, start_date=None, end_date=None, period="2y"):
        """
        Fetch data from Yahoo Finance
        
        Parameters:
        -----------
        ticker : str
            Yahoo Finance ticker symbol (e.g., '^GDAXI' for DAX, 'AAPL', 'SPY')
        start_date : str or None
            Start date in 'YYYY-MM-DD' format
        end_date : str or None  
            End date in 'YYYY-MM-DD' format
        period : str
            Period to download if start/end not specified
            Valid periods: 1d,5d,1mo,3mo,6mo,1y,2y,5y,10y,ytd,max
        """
        try:
            if start_date and end_date:
                data = yf.download(ticker, start=start_date, end=end_date, progress=False)
            else:
                data = yf.download(ticker, period=period, progress=False)
            
            if data.empty:
                raise ValueError(f"No data found for ticker {ticker}")
            
            # Clean up multi-level columns if present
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
            print("Common ticker symbols:")
            print("  DAX: ^GDAXI")
            print("  S&P 500: ^GSPC") 
            print("  NASDAQ: ^IXIC")
            print("  EUROSTOXX: ^STOXX50E")
            return None
        
    def calculate_returns(self):
        """Calculate daily, weekly, and monthly returns"""
        if self.data is None:
            raise ValueError("No data loaded. Use load_data() first.")
        
        prices = self.data[self.price_column]
        
        # Daily returns
        daily_simple = prices.pct_change().dropna()
        daily_log = np.log(prices / prices.shift(1)).dropna()
        
        # Weekly returns (resample to week-end)
        weekly_prices = prices.resample('W').last()
        weekly_simple = weekly_prices.pct_change().dropna()
        weekly_log = np.log(weekly_prices / weekly_prices.shift(1)).dropna()
        
        # Monthly returns (resample to month-end)
        monthly_prices = prices.resample('M').last()
        monthly_simple = monthly_prices.pct_change().dropna()
        monthly_log = np.log(monthly_prices / monthly_prices.shift(1)).dropna()
        
        self.returns_data = {
            'daily': {'simple': daily_simple, 'log': daily_log},
            'weekly': {'simple': weekly_simple, 'log': weekly_log},
            'monthly': {'simple': monthly_simple, 'log': monthly_log}
        }
        
        print(f"✓ Returns calculated for {self.ticker}")
        print(f"  Daily observations: {len(daily_simple)}")
        print(f"  Weekly observations: {len(weekly_simple)}")
        print(f"  Monthly observations: {len(monthly_simple)}")
        
    def analyze_distributions(self):
        """Comprehensive statistical analysis of return distributions"""
        if not self.returns_data:
            self.calculate_returns()
        
        results = {}
        
        for timeframe in ['daily', 'weekly', 'monthly']:
            timeframe_results = {}
            
            for return_type in ['simple', 'log']:
                returns = self.returns_data[timeframe][return_type]
                
                # Basic statistics
                stats_dict = {
                    'mean': returns.mean(),
                    'std': returns.std(),
                    'skewness': stats.skew(returns),
                    'kurtosis': stats.kurtosis(returns),
                    'min': returns.min(),
                    'max': returns.max(),
                    'count': len(returns)
                }
                
                # Percentiles for strategy development
                percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
                for p in percentiles:
                    stats_dict[f'p{p}'] = np.percentile(returns, p)
                
                # Normality tests
                if len(returns) > 3:
                    jb_stat, jb_pvalue = jarque_bera(returns)
                    if len(returns) <= 5000:  # Shapiro-Wilk has sample size limit
                        sw_stat, sw_pvalue = shapiro(returns)
                    else:
                        sw_stat, sw_pvalue = np.nan, np.nan
                    
                    stats_dict.update({
                        'jarque_bera_stat': jb_stat,
                        'jarque_bera_pvalue': jb_pvalue,
                        'shapiro_stat': sw_stat,
                        'shapiro_pvalue': sw_pvalue,
                        'is_normal_jb': jb_pvalue > 0.05,
                        'is_normal_sw': sw_pvalue > 0.05 if not np.isnan(sw_pvalue) else None
                    })
                
                # Volatility metrics
                annualization_factor = {'daily': 252, 'weekly': 52, 'monthly': 12}[timeframe]
                stats_dict['annualized_volatility'] = returns.std() * np.sqrt(annualization_factor)
                
                # Rolling volatility (20-period)
                rolling_vol = returns.rolling(20).std()
                stats_dict['vol_of_vol'] = rolling_vol.std()
                
                timeframe_results[return_type] = stats_dict
            
            results[timeframe] = timeframe_results
        
        self.analysis_results = results
        print(f"✓ Distribution analysis completed for {self.ticker}")
        
    def calculate_var_metrics(self, confidence_levels=[0.95, 0.99]):
        """Calculate Value at Risk and Expected Shortfall"""
        if not self.analysis_results:
            self.analyze_distributions()
        
        var_results = {}
        
        for timeframe in ['daily', 'weekly', 'monthly']:
            var_results[timeframe] = {}
            
            for return_type in ['simple', 'log']:
                returns = self.returns_data[timeframe][return_type]
                var_results[timeframe][return_type] = {}
                
                for conf in confidence_levels:
                    alpha = 1 - conf
                    var = np.percentile(returns, alpha * 100)
                    
                    # Expected Shortfall (Conditional VaR)
                    es = returns[returns <= var].mean()
                    
                    var_results[timeframe][return_type][f'VaR_{int(conf*100)}'] = var
                    var_results[timeframe][return_type][f'ES_{int(conf*100)}'] = es
        
        self.var_results = var_results
        print(f"✓ VaR metrics calculated for {self.ticker}")
        
    def fit_garch_model(self, timeframe='daily', return_type='log'):
        """Fit GARCH model for volatility clustering analysis"""
        returns = self.returns_data[timeframe][return_type] * 100  # Convert to percentage
        
        try:
            # Fit GARCH(1,1) model
            garch_model = arch_model(returns, vol='Garch', p=1, q=1, dist='normal')
            garch_fit = garch_model.fit(disp='off')
            
            # Extract conditional volatility
            cond_vol = garch_fit.conditional_volatility / 100  # Convert back
            
            return {
                'model': garch_fit,
                'conditional_volatility': cond_vol,
                'aic': garch_fit.aic,
                'bic': garch_fit.bic,
                'summary': str(garch_fit.summary())
            }
        except Exception as e:
            print(f"GARCH model fitting failed: {e}")
            return None
    
    def generate_strategy_recommendations(self, prob_thresholds=[0.7, 0.8, 0.85], 
                                        dte_options=[30, 45, 60]):
        """
        Generate probability-based recommendations for selling spreads
        
        Parameters:
        -----------
        prob_thresholds : list
            Probability of profit thresholds to test
        dte_options : list
            Days to expiration options
        """
        if not self.analysis_results:
            self.analyze_distributions()
        
        recommendations = {}
        current_price = self.data[self.price_column].iloc[-1]
        
        for dte in dte_options:
            recommendations[f'{dte}DTE'] = {}
            
            # Calculate expected move for the given timeframe
            daily_vol = self.analysis_results['daily']['log']['std']
            expected_move = daily_vol * np.sqrt(dte) * current_price
            
            for prob in prob_thresholds:
                # For credit spreads, we want to sell at strikes where 
                # probability of staying within range is >= prob
                
                # Calculate strike distances based on normal distribution
                z_score = stats.norm.ppf((1 + prob) / 2)  # Two-tailed
                
                # Strike recommendations
                put_strike = current_price * (1 - z_score * daily_vol * np.sqrt(dte/252))
                call_strike = current_price * (1 + z_score * daily_vol * np.sqrt(dte/252))
                
                recommendations[f'{dte}DTE'][f'prob_{int(prob*100)}'] = {
                    'expected_move': expected_move,
                    'expected_move_pct': expected_move / current_price,
                    'put_strike_suggestion': put_strike,
                    'call_strike_suggestion': call_strike,
                    'put_strike_pct': (put_strike - current_price) / current_price,
                    'call_strike_pct': (call_strike - current_price) / current_price,
                    'range_width': call_strike - put_strike,
                    'theoretical_prob_success': prob
                }
        
        self.strategy_recommendations = recommendations
        print(f"✓ Strategy recommendations generated for {self.ticker}")
        
    def create_summary_report(self):
        """Generate comprehensive summary report"""
        if not self.analysis_results:
            self.analyze_distributions()
        
        print(f"\n{'='*60}")
        print(f"QUANTITATIVE ANALYSIS REPORT: {self.ticker}")
        print(f"{'='*60}")
        
        current_price = self.data[self.price_column].iloc[-1]
        print(f"Current Price: ${current_price:.2f}")
        print(f"Analysis Period: {self.data.index[0].date()} to {self.data.index[-1].date()}")
        
        # Summary statistics table
        print(f"\n{'-'*60}")
        print("RETURN DISTRIBUTION SUMMARY")
        print(f"{'-'*60}")
        
        summary_df = pd.DataFrame()
        for timeframe in ['daily', 'weekly', 'monthly']:
            log_stats = self.analysis_results[timeframe]['log']
            summary_df[timeframe] = [
                f"{log_stats['mean']*100:.3f}%",
                f"{log_stats['std']*100:.2f}%",
                f"{log_stats['annualized_volatility']*100:.1f}%",
                f"{log_stats['skewness']:.3f}",
                f"{log_stats['kurtosis']:.3f}",
                f"{log_stats['min']*100:.2f}%",
                f"{log_stats['max']*100:.2f}%"
            ]
        
        summary_df.index = ['Mean Return', 'Std Dev', 'Ann. Volatility', 
                           'Skewness', 'Kurtosis', 'Min Return', 'Max Return']
        print(summary_df.to_string())
        
        # Normality test results
        print(f"\n{'-'*60}")
        print("NORMALITY TEST RESULTS")
        print(f"{'-'*60}")
        
        for timeframe in ['daily', 'weekly', 'monthly']:
            log_stats = self.analysis_results[timeframe]['log']
            jb_result = "Normal" if log_stats['is_normal_jb'] else "Non-Normal"
            print(f"{timeframe.capitalize():8} | Jarque-Bera p-value: {log_stats['jarque_bera_pvalue']:.4f} ({jb_result})")
        
        # Key percentiles for strategy development
        print(f"\n{'-'*60}")
        print("KEY PERCENTILES (Daily Log Returns)")
        print(f"{'-'*60}")
        
        daily_stats = self.analysis_results['daily']['log']
        percentile_data = {
            'Percentile': ['1%', '5%', '10%', '25%', '75%', '90%', '95%', '99%'],
            'Return': [f"{daily_stats[f'p{p}']*100:.2f}%" for p in [1, 5, 10, 25, 75, 90, 95, 99]]
        }
        percentile_df = pd.DataFrame(percentile_data)
        print(percentile_df.to_string(index=False))
        
        return summary_df
    
    def plot_analysis(self, figsize=(15, 12)):
        """Create comprehensive visualization of the analysis"""
        if not self.returns_data:
            self.calculate_returns()
        
        fig, axes = plt.subplots(3, 3, figsize=figsize)
        fig.suptitle(f'{self.ticker} - Quantitative Analysis Dashboard', fontsize=16, y=0.98)
        
        timeframes = ['daily', 'weekly', 'monthly']
        
        for i, timeframe in enumerate(timeframes):
            returns = self.returns_data[timeframe]['log']
            
            # Distribution histogram
            axes[i, 0].hist(returns * 100, bins=50, alpha=0.7, density=True, color='skyblue')
            axes[i, 0].axvline(returns.mean() * 100, color='red', linestyle='--', label='Mean')
            axes[i, 0].set_title(f'{timeframe.capitalize()} Log Returns Distribution')
            axes[i, 0].set_xlabel('Return (%)')
            axes[i, 0].legend()
            
            # Q-Q plot for normality check
            stats.probplot(returns, dist="norm", plot=axes[i, 1])
            axes[i, 1].set_title(f'{timeframe.capitalize()} Q-Q Plot')
            
            # Rolling volatility
            rolling_vol = returns.rolling(20).std() * np.sqrt(252) * 100
            axes[i, 2].plot(rolling_vol.index, rolling_vol, color='orange', alpha=0.8)
            axes[i, 2].set_title(f'{timeframe.capitalize()} Rolling Volatility (20-period)')
            axes[i, 2].set_ylabel('Annualized Vol (%)')
            axes[i, 2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
        
    def print_strategy_recommendations(self):
        """Print detailed strategy recommendations"""
        if not hasattr(self, 'strategy_recommendations'):
            self.generate_strategy_recommendations()
        
        current_price = self.data[self.price_column].iloc[-1]
        
        print(f"\n{'='*80}")
        print(f"OPTIONS STRATEGY RECOMMENDATIONS: {self.ticker}")
        print(f"Current Price: ${current_price:.2f}")
        print(f"{'='*80}")
        
        for dte, dte_data in self.strategy_recommendations.items():
            print(f"\n{'-'*60}")
            print(f"{dte} STRATEGIES")
            print(f"{'-'*60}")
            
            for prob_key, rec in dte_data.items():
                prob_pct = int(prob_key.split('_')[1])
                print(f"\n{prob_pct}% Probability Target:")
                print(f"  Expected Move: ±${rec['expected_move']:.2f} ({rec['expected_move_pct']*100:.1f}%)")
                print(f"  Put Strike Suggestion: ${rec['put_strike_suggestion']:.2f} ({rec['put_strike_pct']*100:.1f}%)")
                print(f"  Call Strike Suggestion: ${rec['call_strike_suggestion']:.2f} ({rec['call_strike_pct']*100:.1f}%)")
                print(f"  Range Width: ${rec['range_width']:.2f}")


# Yahoo Finance ticker helper
def get_common_tickers():
    """Return dictionary of common ticker symbols for Yahoo Finance"""
    return {
        # Major Indices
        'DAX': '^GDAXI',
        'S&P500': '^GSPC',
        'NASDAQ': '^IXIC', 
        'DOW': '^DJI',
        'FTSE': '^FTSE',
        'NIKKEI': '^N225',
        'EUROSTOXX': '^STOXX50E',
        'CAC40': '^FCHI',
        'ASX200': '^AXJO',
        
        # Popular Stocks
        'APPLE': 'AAPL',
        'MICROSOFT': 'MSFT',
        'TESLA': 'TSLA',
        'NVIDIA': 'NVDA',
        'AMAZON': 'AMZN',
        'GOOGLE': 'GOOGL',
        
        # ETFs
        'SPY': 'SPY',
        'QQQ': 'QQQ',
        'IWM': 'IWM',
        'EFA': 'EFA',
        'VIX': '^VIX'
    }

def quick_analysis(ticker, start_date=None, end_date=None, period="2y"):
    """
    Quick analysis function - fetch data and run complete analysis
    
    Parameters:
    -----------
    ticker : str
        Yahoo Finance ticker symbol or common name from get_common_tickers()
    start_date : str
        Start date 'YYYY-MM-DD' 
    end_date : str
        End date 'YYYY-MM-DD'
    period : str
        Period if dates not specified (1d,5d,1mo,3mo,6mo,1y,2y,5y,10y,ytd,max)
    """
    # Check if ticker is a common name
    common_tickers = get_common_tickers()
    if ticker.upper() in common_tickers:
        yahoo_ticker = common_tickers[ticker.upper()]
        display_name = ticker.upper()
    else:
        yahoo_ticker = ticker
        display_name = ticker
    
    # Initialize analyzer and fetch data
    analyzer = OptionsQuantAnalyzer()
    data = analyzer.fetch_yahoo_data(yahoo_ticker, start_date, end_date, period)
    
    if data is None:
        return None
    
    # Run complete analysis
    analyzer.calculate_returns()
    analyzer.analyze_distributions() 
    analyzer.calculate_var_metrics()
    analyzer.generate_strategy_recommendations()
    
    # Generate reports
    print(f"\n{'-'*80}")
    analyzer.create_summary_report()
    analyzer.print_strategy_recommendations()
    
    # Create plots
    analyzer.plot_analysis()
    
    return analyzer
def create_sample_data(ticker="DAX", start_date="2020-01-01", end_date="2024-01-01", 
                      initial_price=13000, volatility=0.15):
    """
    Create sample data for testing when real data is not available
    Simulates realistic market data with volatility clustering
    """
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    n_days = len(dates)
    
    # Generate returns with some volatility clustering
    np.random.seed(42)
    returns = np.random.normal(0.0005, volatility/np.sqrt(252), n_days)
    
    # Add some volatility clustering
    for i in range(1, n_days):
        if abs(returns[i-1]) > 2 * volatility/np.sqrt(252):
            returns[i] *= 1.5  # Increase volatility after large moves
    
    # Generate price series
    prices = [initial_price]
    for ret in returns[1:]:
        prices.append(prices[-1] * (1 + ret))
    
    df = pd.DataFrame({
        'Date': dates,
        'Close': prices
    })
    df.set_index('Date', inplace=True)
    
    return df

def run_complete_analysis(data, ticker="TEST"):
    """
    Run complete analysis pipeline
    """
    # Initialize analyzer
    analyzer = OptionsQuantAnalyzer(data, ticker)
    
    # Run full analysis
    analyzer.calculate_returns()
    analyzer.analyze_distributions()
    analyzer.calculate_var_metrics()
    analyzer.generate_strategy_recommendations()
    
    # Generate reports
    analyzer.create_summary_report()
    analyzer.print_strategy_recommendations()
    analyzer.plot_analysis()
    
    return analyzer

# Demo execution with real Yahoo Finance data
if __name__ == "__main__":
    print("Options Strategy Quantitative Analysis Framework")
    print("With Yahoo Finance Integration")
    print("=" * 60)
    
    # Show available common tickers
    print("\nCommon Ticker Symbols:")
    tickers = get_common_tickers()
    for name, symbol in list(tickers.items())[:10]:  # Show first 10
        print(f"  {name}: {symbol}")
    print("  ... and more")
    
    print(f"\n{'='*60}")
    print("DEMO: DAX Analysis")
    print(f"{'='*60}")
    
    # Run quick analysis on DAX
    dax_analyzer = quick_analysis('DAX', period='2y')
    
    print(f"\n{'='*60}")
    print("HOW TO USE WITH DIFFERENT TICKERS")
    print(f"{'='*60}")
    print("""
# Quick analysis with common names:
analyzer = quick_analysis('DAX', period='1y')
analyzer = quick_analysis('S&P500', start_date='2022-01-01', end_date='2024-01-01')

# Or use Yahoo Finance symbols directly:
analyzer = quick_analysis('^GDAXI', period='2y')  # DAX
analyzer = quick_analysis('AAPL', period='1y')    # Apple
analyzer = quick_analysis('SPY', period='6mo')    # S&P 500 ETF

# Manual approach:
analyzer = OptionsQuantAnalyzer()
data = analyzer.fetch_yahoo_data('^GDAXI', start_date='2020-01-01')
analyzer.calculate_returns()
analyzer.analyze_distributions()
analyzer.generate_strategy_recommendations()
    """)
    
    print(f"\n{'='*60}")
    print("FRAMEWORK FEATURES")
    print(f"{'='*60}")
    print("""
✓ Automatic Yahoo Finance data fetching
✓ Multi-timeframe return analysis (daily/weekly/monthly)  
✓ Statistical distribution testing
✓ Volatility clustering analysis
✓ VaR and Expected Shortfall calculations
✓ Probability-based options strategy recommendations
✓ Visual analysis dashboards
✓ Comprehensive reporting
    """)