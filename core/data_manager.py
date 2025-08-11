# core/data_manager.py
"""
Data Manager - Handles all data fetching and preprocessing
Best practices: Single responsibility, error handling, data validation
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class DataManager:
    """
    Centralized data management for the quantitative analysis system
    Handles Yahoo Finance data, options data, and preprocessing
    """
    
    def __init__(self):
        self.raw_data = None
        self.processed_data = None
        self.ticker = None
        self.options_data = None
        
        # Common ticker mappings
        self.ticker_map = {
            'DAX': '^GDAXI',
            'S&P500': '^GSPC', 
            'NASDAQ': '^IXIC',
            'DOW': '^DJI',
            'FTSE': '^FTSE',
            'NIKKEI': '^N225',
            'EUROSTOXX': '^STOXX50E',
            'CAC40': '^FCHI',
            'APPLE': 'AAPL',
            'MICROSOFT': 'MSFT',
            'TESLA': 'TSLA',
            'NVIDIA': 'NVDA',
            'AMAZON': 'AMZN',
            'GOOGLE': 'GOOGL',
            'SPY': 'SPY',
            'QQQ': 'QQQ',
            'IWM': 'IWM'
        }
    
    def fetch_market_data(self, ticker, start_date=None, end_date=None, period="2y"):
        """
        Fetch market data from Yahoo Finance with robust error handling
        
        Parameters:
        -----------
        ticker : str
            Ticker symbol or common name
        start_date : str, optional
            Start date in 'YYYY-MM-DD' format
        end_date : str, optional
            End date in 'YYYY-MM-DD' format  
        period : str, optional
            Period if dates not specified (1d,5d,1mo,3mo,6mo,1y,2y,5y,10y,ytd,max)
            
        Returns:
        --------
        pd.DataFrame : Market data with OHLCV
        """
        try:
            # Resolve ticker symbol
            resolved_ticker = self._resolve_ticker(ticker)
            self.ticker = resolved_ticker
            
            print(f"📊 Fetching market data for {resolved_ticker}...")
            
            # Fetch data
            if start_date and end_date:
                data = yf.download(resolved_ticker, start=start_date, end=end_date, 
                                 progress=False, auto_adjust=True, prepost=True)
            else:
                data = yf.download(resolved_ticker, period=period, 
                                 progress=False, auto_adjust=True, prepost=True)
            
            if data.empty:
                raise ValueError(f"No data found for ticker {resolved_ticker}")
            
            # Clean multi-level columns
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.droplevel(1)
            
            # Data validation
            self._validate_data(data)
            
            # Store raw data
            self.raw_data = data
            
            # Create processed dataset with additional features
            self.processed_data = self._create_processed_data(data)
            
            self._print_data_summary()
            
            return self.processed_data
            
        except Exception as e:
            print(f"❌ Error fetching data for {ticker}: {e}")
            self._print_ticker_help()
            return None
    
    def fetch_options_data(self, expiration_date=None):
        """
        Fetch options chain data for the current ticker
        
        Parameters:
        -----------
        expiration_date : str, optional
            Specific expiration date, otherwise uses next available
            
        Returns:
        --------
        dict : Options data with calls and puts
        """
        if not self.ticker:
            print("❌ No ticker loaded. Fetch market data first.")
            return None
            
        try:
            print(f"📈 Fetching options data for {self.ticker}...")
            
            # Create yfinance ticker object
            ticker_obj = yf.Ticker(self.ticker)
            
            # Get available expiration dates
            expirations = ticker_obj.options
            
            if not expirations:
                print(f"❌ No options data available for {self.ticker}")
                return None
            
            # Use specified expiration or next available
            target_expiration = expiration_date if expiration_date else expirations[0]
            
            if target_expiration not in expirations:
                print(f"⚠️ Expiration {target_expiration} not available. Using {expirations[0]}")
                target_expiration = expirations[0]
            
            # Fetch options chain
            options_chain = ticker_obj.option_chain(target_expiration)
            
            # Process and store options data
            self.options_data = {
                'expiration': target_expiration,
                'calls': options_chain.calls,
                'puts': options_chain.puts,
                'available_expirations': list(expirations)
            }
            
            print(f"✅ Options data fetched for expiration: {target_expiration}")
            print(f"   Available expirations: {len(expirations)} dates")
            print(f"   Calls: {len(options_chain.calls)} contracts")
            print(f"   Puts: {len(options_chain.puts)} contracts")
            
            return self.options_data
            
        except Exception as e:
            print(f"❌ Error fetching options data: {e}")
            print("💡 Options data may not be available for indices. Try individual stocks.")
            return None
    
    def get_returns_data(self):
        """
        Calculate returns for different timeframes
        
        Returns:
        --------
        dict : Returns data for daily, weekly, monthly
        """
        if self.processed_data is None:
            raise ValueError("No processed data available. Fetch market data first.")
        
        prices = self.processed_data['Close']
        
        # Daily returns
        daily_simple = prices.pct_change().dropna()
        daily_log = np.log(prices / prices.shift(1)).dropna()
        
        # Weekly returns (resample to Friday close)
        weekly_prices = prices.resample('W-FRI').last()
        weekly_simple = weekly_prices.pct_change().dropna()
        weekly_log = np.log(weekly_prices / weekly_prices.shift(1)).dropna()
        
        # Monthly returns (resample to month end)
        monthly_prices = prices.resample('M').last()
        monthly_simple = monthly_prices.pct_change().dropna()
        monthly_log = np.log(monthly_prices / monthly_prices.shift(1)).dropna()
        
        returns_data = {
            'daily': {
                'simple': daily_simple,
                'log': daily_log,
                'prices': prices
            },
            'weekly': {
                'simple': weekly_simple,
                'log': weekly_log,
                'prices': weekly_prices
            },
            'monthly': {
                'simple': monthly_simple,
                'log': monthly_log,
                'prices': monthly_prices
            }
        }
        
        return returns_data
    
    def _resolve_ticker(self, ticker):
        """Resolve common ticker names to Yahoo Finance symbols"""
        ticker_upper = ticker.upper()
        if ticker_upper in self.ticker_map:
            resolved = self.ticker_map[ticker_upper]
            print(f"🔄 Resolved '{ticker}' → '{resolved}'")
            return resolved
        return ticker
    
    def _validate_data(self, data):
        """Validate fetched data quality"""
        if len(data) < 50:
            raise ValueError(f"Insufficient data: only {len(data)} observations")
        
        # Check for excessive missing values
        missing_pct = data.isnull().sum().max() / len(data)
        if missing_pct > 0.1:
            print(f"⚠️ Warning: {missing_pct:.1%} missing values detected")
        
        # Check for price anomalies
        price_changes = data['Close'].pct_change().abs()
        extreme_moves = (price_changes > 0.2).sum()  # >20% daily moves
        if extreme_moves > 0:
            print(f"⚠️ Warning: {extreme_moves} extreme price moves (>20%) detected")
    
    def _create_processed_data(self, raw_data):
        """Create enhanced dataset with technical indicators"""
        data = raw_data.copy()
        
        # Add technical indicators
        data['Returns'] = data['Close'].pct_change()
        data['Log_Returns'] = np.log(data['Close'] / data['Close'].shift(1))
        
        # Volatility measures
        data['Volatility_20'] = data['Returns'].rolling(20).std() * np.sqrt(252)
        data['Volatility_60'] = data['Returns'].rolling(60).std() * np.sqrt(252)
        
        # Moving averages
        data['SMA_20'] = data['Close'].rolling(20).mean()
        data['SMA_50'] = data['Close'].rolling(50).mean()
        data['SMA_200'] = data['Close'].rolling(200).mean()
        
        # Volume-based indicators (if volume data available)
        if 'Volume' in data.columns and not data['Volume'].isna().all():
            data['Volume_SMA_20'] = data['Volume'].rolling(20).mean()
            data['Volume_Ratio'] = data['Volume'] / data['Volume_SMA_20']
        
        # Price ranges
        data['High_Low_Pct'] = (data['High'] - data['Low']) / data['Close']
        
        return data
    
    def _print_data_summary(self):
        """Print comprehensive data summary"""
        current_price = self.processed_data['Close'].iloc[-1]
        start_date = self.processed_data.index[0].date()
        end_date = self.processed_data.index[-1].date()
        
        print(f"✅ Market data loaded successfully")
        print(f"   Ticker: {self.ticker}")
        print(f"   Period: {start_date} to {end_date}")
        print(f"   Observations: {len(self.processed_data):,}")
        print(f"   Current Price: ${current_price:,.2f}")
        
        # Data quality metrics
        missing_data = self.processed_data.isnull().sum().sum()
        if missing_data > 0:
            print(f"   Missing Values: {missing_data}")
        
        # Recent volatility
        recent_vol = self.processed_data['Returns'].tail(20).std() * np.sqrt(252) * 100
        print(f"   Recent 20-day Vol: {recent_vol:.1f}%")
    
    def _print_ticker_help(self):
        """Print helpful ticker information"""
        print("\n💡 Common ticker symbols:")
        print("   Indices: DAX, S&P500, NASDAQ, FTSE, NIKKEI")
        print("   Stocks: APPLE, TESLA, NVIDIA, MICROSOFT")
        print("   ETFs: SPY, QQQ, IWM")
        print("   Or use Yahoo Finance symbols directly (e.g., '^GDAXI', 'AAPL')")
    
    def get_current_price(self):
        """Get current/latest price"""
        if self.processed_data is not None:
            return self.processed_data['Close'].iloc[-1]
        return None
    
    def get_data_range(self):
        """Get date range of loaded data"""
        if self.processed_data is not None:
            return {
                'start': self.processed_data.index[0],
                'end': self.processed_data.index[-1],
                'days': len(self.processed_data)
            }
        return None

# Example usage and testing
if __name__ == "__main__":
    print("🧪 Testing Data Manager")
    print("=" * 50)
    
    # Initialize data manager
    dm = DataManager()
    
    # Test market data fetching
    print("\n1. Testing Market Data Fetch...")
    data = dm.fetch_market_data('DAX', period='1y')
    
    if data is not None:
        print(f"✅ Market data test passed")
        
        # Test returns calculation
        print("\n2. Testing Returns Calculation...")
        returns = dm.get_returns_data()
        print(f"✅ Returns data calculated:")
        print(f"   Daily returns: {len(returns['daily']['log'])} observations")
        print(f"   Weekly returns: {len(returns['weekly']['log'])} observations")
        print(f"   Monthly returns: {len(returns['monthly']['log'])} observations")
        
        # Test options data (if available)
        print("\n3. Testing Options Data Fetch...")
        options = dm.fetch_options_data()
        if options:
            print(f"✅ Options data test passed")
        else:
            print("ℹ️ Options data not available for this ticker")
    
    print(f"\n✅ Data Manager testing complete!")