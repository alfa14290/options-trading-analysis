# models/garch_models.py
"""
GARCH Models - Advanced volatility modeling and forecasting
Implements multiple GARCH variants optimized for options trading
"""

import pandas as pd
import numpy as np
from arch import arch_model
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class GARCHAnalyzer:
    """
    Advanced GARCH modeling for volatility analysis and forecasting
    Supports multiple GARCH variants optimized for different market conditions
    """
    
    def __init__(self):
        self.models = {}
        self.forecasts = {}
        self.best_model = None
        self.returns_data = None
        
    def fit_garch_models(self, returns_data, model_types=None):
        """
        Fit multiple GARCH models and select the best one
        
        Parameters:
        -----------
        returns_data : pd.Series
            Log returns series (preferably daily)
        model_types : list, optional
            List of model types to fit. Default includes best performers.
            
        Returns:
        --------
        dict : Fitted models with performance metrics
        """
        
        if model_types is None:
            # Best models for options trading based on empirical research
            model_types = [
                ('GARCH', 1, 1),      # Standard GARCH(1,1) - industry standard
                ('GARCH', 1, 2),      # GARCH(1,2) - better for equity indices  
                ('GJR-GARCH', 1, 1),  # Asymmetric GARCH - captures leverage effect
                ('EGARCH', 1, 1),     # Exponential GARCH - handles extreme moves
            ]
        
        self.returns_data = returns_data * 100  # Convert to percentage for stability
        
        print(f"🔬 Fitting GARCH models on {len(returns_data)} observations...")
        print(f"   Models to test: {len(model_types)}")
        
        results = {}
        
        for model_name, p, q in model_types:
            try:
                print(f"   Fitting {model_name}({p},{q})...", end=" ")
                
                # Configure model based on type
                if model_name == 'GARCH':
                    model = arch_model(self.returns_data, vol='Garch', p=p, q=q, 
                                     dist='normal', rescale=False)
                elif model_name == 'GJR-GARCH':
                    model = arch_model(self.returns_data, vol='Garch', p=p, o=1, q=q, 
                                     dist='normal', rescale=False)
                elif model_name == 'EGARCH':
                    model = arch_model(self.returns_data, vol='EGARCH', p=p, q=q, 
                                     dist='normal', rescale=False)
                else:
                    continue
                
                # Fit model with optimized settings
                fitted_model = model.fit(disp='off', show_warning=False, 
                                       options={'maxiter': 1000})
                
                # Calculate performance metrics
                metrics = self._calculate_model_metrics(fitted_model)
                
                results[f"{model_name}({p},{q})"] = {
                    'model': fitted_model,
                    'metrics': metrics,
                    'params': (model_name, p, q)
                }
                
                print(f"✅ AIC: {metrics['aic']:.2f}")
                
            except Exception as e:
                print(f"❌ Failed: {str(e)[:50]}...")
                continue
        
        if not results:
            print("❌ All GARCH models failed to converge")
            return None
        
        # Select best model based on AIC
        self.models = results
        best_model_name = min(results.keys(), key=lambda x: results[x]['metrics']['aic'])
        self.best_model = results[best_model_name]
        
        print(f"\n🏆 Best model: {best_model_name}")
        print(f"   AIC: {self.best_model['metrics']['aic']:.2f}")
        print(f"   Log-Likelihood: {self.best_model['metrics']['log_likelihood']:.2f}")
        
        return results
    
    def generate_volatility_forecast(self, horizon=30, confidence_levels=[0.95]):
        """
        Generate volatility forecasts using the best GARCH model
        
        Parameters:
        -----------
        horizon : int
            Forecast horizon in days
        confidence_levels : list
            Confidence levels for forecast intervals
            
        Returns:
        --------
        dict : Volatility forecasts with confidence intervals
        """
        if self.best_model is None:
            raise ValueError("No GARCH model fitted. Call fit_garch_models() first.")
        
        print(f"📈 Generating {horizon}-day volatility forecast...")
        
        # Generate forecast
        forecast = self.best_model['model'].forecast(horizon=horizon, reindex=False)
        
        # Convert variance forecast to volatility (annualized %)
        vol_forecast = np.sqrt(forecast.variance.values[-1, :] / 100) * np.sqrt(252) * 100
        
        # Calculate confidence intervals
        forecast_intervals = {}
        
        for conf in confidence_levels:
            alpha = 1 - conf
            z_score = stats.norm.ppf(1 - alpha/2)
            
            # Approximate confidence intervals (simplified approach)
            current_vol = vol_forecast[0]
            vol_std = np.std(vol_forecast) if len(vol_forecast) > 1 else current_vol * 0.1
            
            lower_bound = vol_forecast - z_score * vol_std
            upper_bound = vol_forecast + z_score * vol_std
            
            forecast_intervals[f'{conf:.0%}'] = {
                'lower': np.maximum(lower_bound, vol_forecast * 0.5),  # Floor at 50% of forecast
                'upper': np.minimum(upper_bound, vol_forecast * 2.0)   # Cap at 200% of forecast
            }
        
        # Create forecast results
        forecast_dates = pd.date_range(
            start=self.returns_data.index[-1] + pd.Timedelta(days=1),
            periods=horizon,
            freq='D'
        )
        
        forecast_results = {
            'dates': forecast_dates,
            'volatility_forecast': vol_forecast,
            'confidence_intervals': forecast_intervals,
            'model_used': self.best_model['params'][0],
            'current_volatility': self._get_current_realized_vol()
        }
        
        self.forecasts = forecast_results
        
        # Print summary
        print(f"✅ Forecast generated:")
        print(f"   Current realized vol: {forecast_results['current_volatility']:.1f}%")
        print(f"   Day 1 forecast: {vol_forecast[0]:.1f}%")
        print(f"   Day {horizon} forecast: {vol_forecast[-1]:.1f}%")
        print(f"   Average forecast: {np.mean(vol_forecast):.1f}%")
        
        return forecast_results
    
    def detect_volatility_regime(self):
        """
        Detect current volatility regime using GARCH conditional volatility
        
        Returns:
        --------
        dict : Regime analysis results
        """
        if self.best_model is None:
            raise ValueError("No GARCH model fitted.")
        
        # Get conditional volatility from GARCH model
        cond_vol = self.best_model['model'].conditional_volatility / 100 * np.sqrt(252) * 100
        
        # Define regime thresholds based on historical distribution
        vol_25th = np.percentile(cond_vol, 25)
        vol_75th = np.percentile(cond_vol, 75)
        current_vol = cond_vol.iloc[-1]
        
        # Determine regime
        if current_vol < vol_25th:
            regime = "LOW_VOLATILITY"
            regime_description = "Calm market conditions"
            trading_implication = "Favorable for selling premium"
        elif current_vol > vol_75th:
            regime = "HIGH_VOLATILITY"
            regime_description = "Elevated market stress"
            trading_implication = "Reduce position sizes, consider long vol"
        else:
            regime = "NORMAL_VOLATILITY"
            regime_description = "Standard market conditions"
            trading_implication = "Normal trading parameters"
        
        # Volatility trend analysis
        recent_trend = cond_vol.tail(5).mean() / cond_vol.tail(20).mean()
        
        if recent_trend > 1.1:
            trend = "INCREASING"
        elif recent_trend < 0.9:
            trend = "DECREASING"
        else:
            trend = "STABLE"
        
        # Volatility clustering analysis
        vol_changes = cond_vol.pct_change().abs()
        clustering_score = vol_changes.rolling(10).mean().iloc[-1]
        
        regime_results = {
            'regime': regime,
            'description': regime_description,
            'trading_implication': trading_implication,
            'current_vol': current_vol,
            'percentile': (current_vol - cond_vol.min()) / (cond_vol.max() - cond_vol.min()),
            'trend': trend,
            'trend_ratio': recent_trend,
            'clustering_score': clustering_score,
            'vol_25th': vol_25th,
            'vol_75th': vol_75th
        }
        
        return regime_results
    
    def calculate_vol_risk_metrics(self):
        """
        Calculate volatility-based risk metrics for options trading
        
        Returns:
        --------
        dict : Advanced risk metrics
        """
        if self.best_model is None:
            raise ValueError("No GARCH model fitted.")
        
        cond_vol = self.best_model['model'].conditional_volatility / 100 * np.sqrt(252) * 100
        
        # Volatility VaR (probability of vol exceeding certain levels)
        vol_var_95 = np.percentile(cond_vol, 95)
        vol_var_99 = np.percentile(cond_vol, 99)
        
        # Expected volatility shortfall
        vol_es_95 = cond_vol[cond_vol >= vol_var_95].mean()
        vol_es_99 = cond_vol[cond_vol >= vol_var_99].mean()
        
        # Volatility jump detection
        vol_jumps = (cond_vol.pct_change() > 0.3).sum()  # >30% vol increases
        jump_frequency = vol_jumps / len(cond_vol) * 252  # Annualized frequency
        
        # Volatility mean reversion speed (half-life)
        vol_mean = cond_vol.mean()
        vol_deviations = np.abs(cond_vol - vol_mean)
        half_life = self._calculate_half_life(vol_deviations)
        
        risk_metrics = {
            'vol_var_95': vol_var_95,
            'vol_var_99': vol_var_99,
            'vol_es_95': vol_es_95,
            'vol_es_99': vol_es_99,
            'vol_jump_frequency': jump_frequency,
            'vol_half_life': half_life,
            'current_vol_zscore': (cond_vol.iloc[-1] - vol_mean) / cond_vol.std()
        }
        
        return risk_metrics
    
    def _calculate_model_metrics(self, fitted_model):
        """Calculate comprehensive model performance metrics"""
        try:
            metrics = {
                'aic': fitted_model.aic,
                'bic': fitted_model.bic,
                'log_likelihood': fitted_model.loglikelihood,
                'params': len(fitted_model.params),
                'convergence': fitted_model.convergence_flag == 0
            }
            
            # Additional diagnostics
            residuals = fitted_model.resid
            std_residuals = residuals / fitted_model.conditional_volatility
            
            # Ljung-Box test for serial correlation in standardized residuals
            if len(std_residuals) > 10:
                ljung_box_stat = self._ljung_box_test(std_residuals**2, lags=10)
                metrics['ljung_box_pvalue'] = ljung_box_stat
            
            return metrics
            
        except Exception as e:
            return {'aic': np.inf, 'error': str(e)}
    
    def _get_current_realized_vol(self):
        """Calculate current realized volatility"""
        if self.returns_data is not None:
            recent_returns = self.returns_data.tail(20) / 100  # Convert back to decimal
            return recent_returns.std() * np.sqrt(252) * 100
        return np.nan
    
    def _calculate_half_life(self, series):
        """Calculate half-life of mean reversion"""
        try:
            # Simple approach: fit AR(1) and calculate half-life
            lagged = series.shift(1).dropna()
            current = series[1:]
            
            if len(lagged) > 10:
                slope = np.corrcoef(lagged, current)[0, 1]
                if slope > 0 and slope < 1:
                    half_life = -np.log(2) / np.log(slope)
                    return min(half_life, 252)  # Cap at 1 year
            return np.nan
        except:
            return np.nan
    
    def _ljung_box_test(self, residuals, lags=10):
        """Simplified Ljung-Box test for serial correlation"""
        try:
            n = len(residuals)
            autocorrs = [residuals.autocorr(lag=i) for i in range(1, lags+1)]
            lb_stat = n * (n + 2) * sum([(autocorrs[i]**2)/(n-i-1) for i in range(lags)])
            
            # Compare to chi-square critical value (simplified)
            critical_value = 18.31  # Chi-square(10, 0.05)
            return 1.0 if lb_stat < critical_value else 0.0
        except:
            return 0.5
    
    def get_trading_signals(self):
        """
        Generate concrete trading signals based on GARCH analysis
        
        Returns:
        --------
        dict : Trading signals and recommendations
        """
        if not hasattr(self, 'forecasts') or not self.forecasts:
            self.generate_volatility_forecast()
        
        regime = self.detect_volatility_regime()
        risk_metrics = self.calculate_vol_risk_metrics()
        
        # Generate signals
        signals = {
            'vol_regime': regime['regime'],
            'vol_trend': regime['trend'],
            'current_vol': regime['current_vol'],
            'vol_forecast_1d': self.forecasts['volatility_forecast'][0],
            'vol_forecast_7d': np.mean(self.forecasts['volatility_forecast'][:7]),
            'vol_forecast_30d': np.mean(self.forecasts['volatility_forecast']),
        }
        
        # Trading recommendations
        if regime['regime'] == 'LOW_VOLATILITY' and regime['trend'] == 'STABLE':
            signals['primary_strategy'] = 'SELL_PREMIUM'
            signals['position_sizing'] = 'AGGRESSIVE'
            signals['recommended_strategies'] = ['Iron Condor', 'Short Strangle', 'Covered Calls']
            
        elif regime['regime'] == 'HIGH_VOLATILITY' and regime['trend'] == 'INCREASING':
            signals['primary_strategy'] = 'BUY_VOLATILITY'
            signals['position_sizing'] = 'CONSERVATIVE'
            signals['recommended_strategies'] = ['Long Straddle', 'Long Strangle', 'Calendar Spreads']
            
        elif regime['trend'] == 'DECREASING' and regime['regime'] != 'HIGH_VOLATILITY':
            signals['primary_strategy'] = 'FADE_VOLATILITY'
            signals['position_sizing'] = 'MODERATE'
            signals['recommended_strategies'] = ['Short Volatility', 'Iron Butterfly', 'Ratio Spreads']
            
        else:
            signals['primary_strategy'] = 'NEUTRAL'
            signals['position_sizing'] = 'STANDARD'
            signals['recommended_strategies'] = ['Balanced Portfolio', 'Delta Neutral']
        
        # Risk alerts
        signals['risk_alerts'] = []
        
        if risk_metrics['current_vol_zscore'] > 2:
            signals['risk_alerts'].append('Volatility >2 std devs above mean')
        
        if risk_metrics['vol_jump_frequency'] > 50:  # More than 50 jumps per year
            signals['risk_alerts'].append('High volatility jump frequency detected')
        
        if regime['clustering_score'] > 0.1:
            signals['risk_alerts'].append('Strong volatility clustering - expect persistence')
        
        return signals
    
    def print_garch_summary(self):
        """Print comprehensive GARCH analysis summary"""
        if self.best_model is None:
            print("❌ No GARCH model available")
            return
        
        print(f"\n{'='*60}")
        print("GARCH VOLATILITY ANALYSIS")
        print(f"{'='*60}")
        
        # Model information
        model_name = self.best_model['params'][0]
        print(f"Best Model: {model_name}")
        print(f"AIC: {self.best_model['metrics']['aic']:.2f}")
        print(f"Convergence: {'✅' if self.best_model['metrics']['convergence'] else '❌'}")
        
        # Regime analysis
        regime = self.detect_volatility_regime()
        print(f"\nCurrent Regime: {regime['regime']}")
        print(f"Description: {regime['description']}")
        print(f"Volatility: {regime['current_vol']:.1f}% (percentile: {regime['percentile']:.0%})")
        print(f"Trend: {regime['trend']}")
        print(f"Trading Implication: {regime['trading_implication']}")
        
        # Forecasts
        if hasattr(self, 'forecasts') and self.forecasts:
            print(f"\nVolatility Forecasts:")
            print(f"  Current: {self.forecasts['current_volatility']:.1f}%")
            print(f"  1-Day: {self.forecasts['volatility_forecast'][0]:.1f}%")
            print(f"  7-Day Avg: {np.mean(self.forecasts['volatility_forecast'][:7]):.1f}%")
            print(f"  30-Day Avg: {np.mean(self.forecasts['volatility_forecast']):.1f}%")
        
        # Risk metrics
        risk_metrics = self.calculate_vol_risk_metrics()
        print(f"\nRisk Metrics:")
        print(f"  Vol VaR (95%): {risk_metrics['vol_var_95']:.1f}%")
        print(f"  Vol Jump Frequency: {risk_metrics['vol_jump_frequency']:.0f}/year")
        print(f"  Mean Reversion Half-Life: {risk_metrics['vol_half_life']:.0f} days")
        
        # Trading signals
        signals = self.get_trading_signals()
        print(f"\nTrading Signals:")
        print(f"  Primary Strategy: {signals['primary_strategy']}")
        print(f"  Position Sizing: {signals['position_sizing']}")
        print(f"  Recommended: {', '.join(signals['recommended_strategies'])}")
        
        if signals['risk_alerts']:
            print(f"\n⚠️ Risk Alerts:")
            for alert in signals['risk_alerts']:
                print(f"    • {alert}")

# Example usage and testing
if __name__ == "__main__":
    print("🧪 Testing GARCH Models")
    print("=" * 50)
    
    # Generate sample data for testing
    np.random.seed(42)
    n_obs = 1000
    
    # Create realistic return series with volatility clustering
    returns = []
    vol = 0.02  # Initial volatility
    
    for i in range(n_obs):
        # GARCH-like volatility updating
        vol = 0.000001 + 0.05 * (returns[-1]**2 if returns else 0.0004) + 0.9 * vol
        ret = np.random.normal(0, vol)
        returns.append(ret)
    
    # Convert to pandas series
    dates = pd.date_range(start='2020-01-01', periods=n_obs, freq='D')
    returns_series = pd.Series(returns, index=dates)
    
    print(f"✅ Generated test data: {len(returns_series)} observations")
    
    # Initialize GARCH analyzer
    garch = GARCHAnalyzer()
    
    # Fit models
    print(f"\n1. Fitting GARCH models...")
    models = garch.fit_garch_models(returns_series)
    
    if models:
        print(f"✅ Successfully fitted {len(models)} models")
        
        # Generate forecasts
        print(f"\n2. Generating volatility forecasts...")
        forecasts = garch.generate_volatility_forecast(horizon=30)
        
        # Print comprehensive summary
        print(f"\n3. GARCH Analysis Summary:")
        garch.print_garch_summary()
        
        print(f"\n✅ GARCH testing complete!")
    else:
        print(f"❌ GARCH model fitting failed")