# options/options_data.py
"""
Options Data Handler - Comprehensive options chain analysis
Handles implied volatility, Greeks, open interest, and options flow analysis
"""

import pandas as pd
import numpy as np
import yfinance as yf
from scipy.stats import norm
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class OptionsDataHandler:
    """
    Comprehensive options data analysis and implied volatility surface modeling
    Integrates with market data for complete options trading analysis
    """
    
    def __init__(self, ticker=None, underlying_price=None):
        self.ticker = ticker
        self.underlying_price = underlying_price
        self.options_chains = {}
        self.iv_surface = None
        self.greeks_data = {}
        self.flow_analysis = {}
        
    def fetch_options_chains(self, expiration_dates=None, max_expirations=8):
        """
        Fetch comprehensive options chains for multiple expirations
        
        Parameters:
        -----------
        expiration_dates : list, optional
            Specific expiration dates to fetch
        max_expirations : int
            Maximum number of expirations to fetch if dates not specified
            
        Returns:
        --------
        dict : Complete options chains with metadata
        """
        if not self.ticker:
            raise ValueError("Ticker not set. Initialize with ticker symbol.")
        
        try:
            print(f"📊 Fetching options chains for {self.ticker}...")
            
            # Create yfinance ticker object
            ticker_obj = yf.Ticker(self.ticker)
            available_expirations = ticker_obj.options
            
            if not available_expirations:
                print(f"❌ No options available for {self.ticker}")
                return None
            
            # Determine which expirations to fetch
            if expiration_dates:
                target_expirations = [exp for exp in expiration_dates if exp in available_expirations]
            else:
                target_expirations = available_expirations[:max_expirations]
            
            print(f"   Fetching {len(target_expirations)} expiration cycles...")
            
            chains_data = {}
            
            for exp_date in target_expirations:
                try:
                    print(f"   Processing {exp_date}...", end=" ")
                    
                    # Fetch options chain
                    chain = ticker_obj.option_chain(exp_date)
                    
                    # Calculate days to expiration
                    exp_datetime = datetime.strptime(exp_date, '%Y-%m-%d')
                    dte = (exp_datetime - datetime.now()).days
                    
                    # Process calls and puts
                    calls = self._process_options_data(chain.calls, 'call', dte, exp_date)
                    puts = self._process_options_data(chain.puts, 'put', dte, exp_date)
                    
                    chains_data[exp_date] = {
                        'calls': calls,
                        'puts': puts,
                        'dte': dte,
                        'expiration': exp_date,
                        'total_contracts': len(calls) + len(puts)
                    }
                    
                    print(f"✅ {len(calls)}C/{len(puts)}P")
                    
                except Exception as e:
                    print(f"❌ Error: {str(e)[:30]}...")
                    continue
            
            if chains_data:
                self.options_chains = chains_data
                print(f"✅ Successfully loaded {len(chains_data)} expiration cycles")
                self._update_underlying_price()
                return chains_data
            else:
                print(f"❌ Failed to load any options chains")
                return None
                
        except Exception as e:
            print(f"❌ Error fetching options chains: {e}")
            return None
    
    def _process_options_data(self, options_df, option_type, dte, exp_date):
        """Process raw options data and add calculated fields"""
        if options_df.empty:
            return pd.DataFrame()
        
        # Create processed dataframe
        processed = options_df.copy()
        
        # Add calculated fields
        processed['optionType'] = option_type
        processed['dte'] = dte
        processed['expiration'] = exp_date
        
        # Calculate moneyness
        if self.underlying_price:
            processed['moneyness'] = processed['strike'] / self.underlying_price
            processed['distanceFromSpot'] = (processed['strike'] - self.underlying_price) / self.underlying_price
        
        # Calculate bid-ask spread metrics
        processed['bidAskSpread'] = processed['ask'] - processed['bid']
        processed['bidAskSpreadPct'] = processed['bidAskSpread'] / ((processed['ask'] + processed['bid']) / 2)
        processed['midPrice'] = (processed['ask'] + processed['bid']) / 2
        
        # Liquidity score (combination of volume and open interest)
        processed['liquidityScore'] = (
            processed['volume'].fillna(0) * 0.7 + 
            processed['openInterest'].fillna(0) * 0.3
        )
        
        # Time value calculation
        if option_type == 'call':
            intrinsic = np.maximum(self.underlying_price - processed['strike'], 0)
        else:
            intrinsic = np.maximum(processed['strike'] - self.underlying_price, 0)
        
        processed['intrinsicValue'] = intrinsic
        processed['timeValue'] = processed['midPrice'] - intrinsic
        processed['timeValuePct'] = processed['timeValue'] / processed['midPrice']
        
        return processed
    
    def build_iv_surface(self, min_volume=10, min_open_interest=50):
        """
        Build implied volatility surface from options chains
        
        Parameters:
        -----------
        min_volume : int
            Minimum volume filter for IV calculation
        min_open_interest : int
            Minimum open interest filter
            
        Returns:
        --------
        pd.DataFrame : IV surface with strikes, expirations, and IVs
        """
        if not self.options_chains:
            raise ValueError("No options chains loaded. Call fetch_options_chains() first.")
        
        print(f"🌊 Building implied volatility surface...")
        
        iv_data = []
        
        for exp_date, chain_data in self.options_chains.items():
            dte = chain_data['dte']
            
            if dte <= 0:  # Skip expired options
                continue
            
            # Process calls and puts
            for option_type in ['calls', 'puts']:
                options_df = chain_data[option_type]
                
                if options_df.empty:
                    continue
                
                # Filter for liquid options
                liquid_options = options_df[
                    (options_df['volume'].fillna(0) >= min_volume) |
                    (options_df['openInterest'].fillna(0) >= min_open_interest)
                ]
                
                for _, option in liquid_options.iterrows():
                    # Calculate implied volatility using Black-Scholes approximation
                    iv = self._calculate_implied_volatility(
                        option['midPrice'],
                        option['strike'],
                        dte,
                        option_type.rstrip('s'),  # Remove 's' from calls/puts
                        risk_free_rate=0.05  # Approximate risk-free rate
                    )
                    
                    if iv and 0.05 < iv < 3.0:  # Reasonable IV range (5% to 300%)
                        iv_data.append({
                            'expiration': exp_date,
                            'dte': dte,
                            'strike': option['strike'],
                            'optionType': option_type.rstrip('s'),
                            'impliedVolatility': iv,
                            'moneyness': option.get('moneyness', option['strike'] / self.underlying_price),
                            'volume': option['volume'],
                            'openInterest': option['openInterest'],
                            'midPrice': option['midPrice'],
                            'delta': option.get('delta', np.nan)
                        })
        
        if iv_data:
            self.iv_surface = pd.DataFrame(iv_data)
            print(f"✅ IV surface built with {len(iv_data)} data points")
            return self.iv_surface
        else:
            print(f"❌ Insufficient data to build IV surface")
            return None
    
    def analyze_iv_term_structure(self):
        """
        Analyze implied volatility term structure
        
        Returns:
        --------
        dict : Term structure analysis results
        """
        if self.iv_surface is None:
            self.build_iv_surface()
        
        if self.iv_surface is None:
            return None
        
        print(f"📈 Analyzing IV term structure...")
        
        # Calculate ATM IV for each expiration
        atm_iv_data = []
        
        for exp_date in self.iv_surface['expiration'].unique():
            exp_data = self.iv_surface[self.iv_surface['expiration'] == exp_date]
            
            # Find ATM options (closest to moneyness = 1.0)
            exp_data['atm_distance'] = np.abs(exp_data['moneyness'] - 1.0)
            atm_options = exp_data.nsmallest(4, 'atm_distance')  # Top 4 closest to ATM
            
            if not atm_options.empty:
                atm_iv = atm_options['impliedVolatility'].mean()
                dte = exp_data['dte'].iloc[0]
                
                atm_iv_data.append({
                    'expiration': exp_date,
                    'dte': dte,
                    'atm_iv': atm_iv,
                    'data_points': len(atm_options)
                })
        
        if not atm_iv_data:
            return None
        
        term_structure_df = pd.DataFrame(atm_iv_data).sort_values('dte')
        
        # Calculate term structure metrics
        short_term_iv = term_structure_df[term_structure_df['dte'] <= 45]['atm_iv'].mean()
        long_term_iv = term_structure_df[term_structure_df['dte'] >= 90]['atm_iv'].mean()
        
        # Determine term structure shape
        if pd.isna(long_term_iv) or pd.isna(short_term_iv):
            term_structure_shape = "INSUFFICIENT_DATA"
        elif long_term_iv > short_term_iv * 1.1:
            term_structure_shape = "CONTANGO"
            shape_description = "Upward sloping - long-term vol > short-term vol"
        elif short_term_iv > long_term_iv * 1.1:
            term_structure_shape = "BACKWARDATION"
            shape_description = "Downward sloping - short-term vol > long-term vol"
        else:
            term_structure_shape = "FLAT"
            shape_description = "Relatively flat term structure"
        
        results = {
            'term_structure_data': term_structure_df,
            'shape': term_structure_shape,
            'shape_description': shape_description,
            'short_term_iv': short_term_iv,
            'long_term_iv': long_term_iv,
            'iv_spread': long_term_iv - short_term_iv if not pd.isna(long_term_iv) and not pd.isna(short_term_iv) else np.nan
        }
        
        print(f"✅ Term structure: {term_structure_shape}")
        print(f"   Short-term IV: {short_term_iv:.1%}")
        print(f"   Long-term IV: {long_term_iv:.1%}")
        
        return results
    
    def analyze_volatility_skew(self):
        """
        Analyze volatility skew (IV smile) for different expirations
        
        Returns:
        --------
        dict : Skew analysis for each expiration
        """
        if self.iv_surface is None:
            return None
        
        print(f"😊 Analyzing volatility skew...")
        
        skew_results = {}
        
        for exp_date in self.iv_surface['expiration'].unique():
            exp_data = self.iv_surface[self.iv_surface['expiration'] == exp_date]
            dte = exp_data['dte'].iloc[0]
            
            if len(exp_data) < 5:  # Need sufficient data points
                continue
            
            # Separate puts and calls
            calls = exp_data[exp_data['optionType'] == 'call']
            puts = exp_data[exp_data['optionType'] == 'put']
            
            # Calculate skew metrics
            otm_puts = puts[puts['moneyness'] < 0.95]  # OTM puts
            otm_calls = calls[calls['moneyness'] > 1.05]  # OTM calls
            atm_options = exp_data[np.abs(exp_data['moneyness'] - 1.0) < 0.05]  # ATM
            
            if not otm_puts.empty and not atm_options.empty:
                put_skew = otm_puts['impliedVolatility'].mean() - atm_options['impliedVolatility'].mean()
            else:
                put_skew = np.nan
            
            if not otm_calls.empty and not atm_options.empty:
                call_skew = otm_calls['impliedVolatility'].mean() - atm_options['impliedVolatility'].mean()
            else:
                call_skew = np.nan
            
            # Overall skew assessment
            if not pd.isna(put_skew) and put_skew > 0.02:  # 2% higher IV for puts
                skew_type = "PUT_SKEW"
                skew_description = "Higher IV for downside protection"
            elif not pd.isna(call_skew) and call_skew > 0.02:
                skew_type = "CALL_SKEW"  
                skew_description = "Higher IV for upside exposure"
            else:
                skew_type = "NEUTRAL"
                skew_description = "Relatively symmetric IV"
            
            skew_results[exp_date] = {
                'dte': dte,
                'skew_type': skew_type,
                'description': skew_description,
                'put_skew': put_skew,
                'call_skew': call_skew,
                'atm_iv': atm_options['impliedVolatility'].mean() if not atm_options.empty else np.nan,
                'data_points': len(exp_data)
            }
        
        print(f"✅ Skew analysis completed for {len(skew_results)} expirations")
        
        return skew_results
    
    def analyze_options_flow(self):
        """
        Analyze options flow and positioning
        
        Returns:
        --------
        dict : Options flow analysis
        """
        if not self.options_chains:
            return None
        
        print(f"🌊 Analyzing options flow...")
        
        flow_data = {
            'total_volume': 0,
            'total_open_interest': 0,
            'call_put_volume_ratio': np.nan,
            'call_put_oi_ratio': np.nan,
            'high_volume_strikes': [],
            'high_oi_strikes': [],
            'unusual_activity': []
        }
        
        all_calls_volume = 0
        all_puts_volume = 0
        all_calls_oi = 0
        all_puts_oi = 0
        
        high_activity_threshold = 1000  # Volume threshold for "high activity"
        
        for exp_date, chain_data in self.options_chains.items():
            # Analyze calls
            calls = chain_data['calls']
            if not calls.empty:
                calls_volume = calls['volume'].fillna(0).sum()
                calls_oi = calls['openInterest'].fillna(0).sum()
                all_calls_volume += calls_volume
                all_calls_oi += calls_oi
                
                # Find high activity strikes
                high_vol_calls = calls[calls['volume'].fillna(0) > high_activity_threshold]
                for _, option in high_vol_calls.iterrows():
                    flow_data['high_volume_strikes'].append({
                        'strike': option['strike'],
                        'expiration': exp_date,
                        'type': 'call',
                        'volume': option['volume'],
                        'openInterest': option['openInterest']
                    })
            
            # Analyze puts
            puts = chain_data['puts']
            if not puts.empty:
                puts_volume = puts['volume'].fillna(0).sum()
                puts_oi = puts['openInterest'].fillna(0).sum()
                all_puts_volume += puts_volume
                all_puts_oi += puts_oi
                
                # Find high activity strikes
                high_vol_puts = puts[puts['volume'].fillna(0) > high_activity_threshold]
                for _, option in high_vol_puts.iterrows():
                    flow_data['high_volume_strikes'].append({
                        'strike': option['strike'],
                        'expiration': exp_date,
                        'type': 'put',
                        'volume': option['volume'],
                        'openInterest': option['openInterest']
                    })
        
        # Calculate ratios
        flow_data['total_volume'] = all_calls_volume + all_puts_volume
        flow_data['total_open_interest'] = all_calls_oi + all_puts_oi
        
        if all_puts_volume > 0:
            flow_data['call_put_volume_ratio'] = all_calls_volume / all_puts_volume
        
        if all_puts_oi > 0:
            flow_data['call_put_oi_ratio'] = all_calls_oi / all_puts_oi
        
        # Sort high activity strikes
        flow_data['high_volume_strikes'] = sorted(
            flow_data['high_volume_strikes'],
            key=lambda x: x['volume'],
            reverse=True
        )[:10]  # Top 10
        
        self.flow_analysis = flow_data
        
        print(f"✅ Flow analysis completed")
        print(f"   Total volume: {flow_data['total_volume']:,}")
        print(f"   Call/Put volume ratio: {flow_data['call_put_volume_ratio']:.2f}")
        print(f"   High activity strikes: {len(flow_data['high_volume_strikes'])}")
        
        return flow_data
    
    def _calculate_implied_volatility(self, option_price, strike, dte, option_type, risk_free_rate=0.05):
        """
        Calculate implied volatility using Newton-Raphson method
        Simplified Black-Scholes implementation
        """
        if not self.underlying_price or dte <= 0 or option_price <= 0:
            return None
        
        try:
            # Initial guess
            iv = 0.2  # 20%
            
            T = dte / 365.0  # Time to expiration in years
            S = self.underlying_price
            K = strike
            r = risk_free_rate
            
            for i in range(100):  # Maximum iterations
                # Calculate d1 and d2
                d1 = (np.log(S/K) + (r + 0.5*iv**2)*T) / (iv*np.sqrt(T))
                d2 = d1 - iv*np.sqrt(T)
                
                # Calculate option price using Black-Scholes
                if option_type == 'call':
                    calc_price = S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
                    vega = S * norm.pdf(d1) * np.sqrt(T)
                else:  # put
                    calc_price = K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)
                    vega = S * norm.pdf(d1) * np.sqrt(T)
                
                # Calculate price difference
                price_diff = calc_price - option_price
                
                # Check convergence
                if abs(price_diff) < 0.001:
                    return iv
                
                # Newton-Raphson update
                if vega != 0:
                    iv = iv - price_diff / vega
                else:
                    break
                
                # Keep IV in reasonable bounds
                iv = max(0.01, min(3.0, iv))
            
            return iv if 0.05 < iv < 3.0 else None
            
        except:
            return None
    
    def _update_underlying_price(self):
        """Update underlying price from options data if not set"""
        if self.underlying_price is None and self.options_chains:
            # Try to get underlying price from first chain
            first_chain = next(iter(self.options_chains.values()))
            
            if not first_chain['calls'].empty:
                # Use ATM call to estimate underlying price
                calls = first_chain['calls']
                atm_call = calls.iloc[(calls['strike'] - calls['strike'].median()).abs().argsort()[:1]]
                
                if not atm_call.empty:
                    self.underlying_price = atm_call['strike'].iloc[0]
                    print(f"📍 Estimated underlying price: ${self.underlying_price:.2f}")
    
    def get_strategy_recommendations(self, garch_signals=None):
        """
        Generate options strategy recommendations based on IV analysis
        
        Parameters:
        -----------
        garch_signals : dict, optional
            GARCH model signals to integrate
            
        Returns:
        --------
        dict : Strategy recommendations
        """
        if not self.options_chains:
            return None
        
        recommendations = {
            'iv_based_strategies': [],
            'flow_based_strategies': [],
            'integrated_strategies': []
        }
        
        # IV-based recommendations
        term_structure = self.analyze_iv_term_structure()
        skew_analysis = self.analyze_volatility_skew()
        
        if term_structure:
            if term_structure['shape'] == 'CONTANGO':
                recommendations['iv_based_strategies'].append({
                    'strategy': 'Calendar Spreads',
                    'rationale': 'Long-term IV > Short-term IV',
                    'implementation': 'Sell short-term, buy long-term options'
                })
            elif term_structure['shape'] == 'BACKWARDATION':
                recommendations['iv_based_strategies'].append({
                    'strategy': 'Reverse Calendar',
                    'rationale': 'Short-term IV > Long-term IV',
                    'implementation': 'Buy short-term, sell long-term options'
                })
        
        # Skew-based recommendations
        if skew_analysis:
            dominant_skew = max(skew_analysis.items(), key=lambda x: x[1]['dte'])
            if dominant_skew[1]['skew_type'] == 'PUT_SKEW':
                recommendations['iv_based_strategies'].append({
                    'strategy': 'Put Spread Sales',
                    'rationale': 'Elevated put IV - sell rich downside protection',
                    'implementation': 'Sell put spreads, especially OTM puts'
                })
        
        # Integration with GARCH signals
        if garch_signals:
            if garch_signals.get('primary_strategy') == 'SELL_PREMIUM':
                recommendations['integrated_strategies'].append({
                    'strategy': 'Premium Selling Campaign',
                    'rationale': 'GARCH shows low vol regime + options data supports',
                    'implementation': 'Iron condors, short strangles, covered calls'
                })
            elif garch_signals.get('primary_strategy') == 'BUY_VOLATILITY':
                recommendations['integrated_strategies'].append({
                    'strategy': 'Long Volatility Positions',
                    'rationale': 'GARCH predicts vol expansion',
                    'implementation': 'Long straddles, strangles, or volatility swaps'
                })
        
        return recommendations
    
    def print_options_summary(self):
        """Print comprehensive options analysis summary"""
        if not self.options_chains:
            print("❌ No options data available")
            return
        
        print(f"\n{'='*60}")
        print(f"OPTIONS ANALYSIS SUMMARY: {self.ticker}")
        print(f"{'='*60}")
        print(f"Underlying Price: ${self.underlying_price:.2f}")
        print(f"