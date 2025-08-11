# risk_management.py
"""
Advanced Risk Management System
Integrates Kelly Criterion, GARCH regimes, VAR, and Expected Shortfall
"""

import pandas as pd
import numpy as np
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')

class AdvancedRiskManager:
    """
    Comprehensive risk management system integrating:
    - Kelly Criterion money management
    - GARCH regime-based position sizing
    - VAR and Expected Shortfall calculations
    - Consecutive loss analysis
    """
    
    def __init__(self):
        # Kelly Criterion money management table
        self.kelly_table = {
            80: {'certain_losses': 4, 'possible_range': (5, 7), 'impossible': 8, 'obs': 0.0125, 'oas': 80},
            70: {'certain_losses': 4, 'possible_range': (6, 8), 'impossible': 11, 'obs': 0.0091, 'oas': 110},
            60: {'certain_losses': 6, 'possible_range': (8, 11), 'impossible': 15, 'obs': 0.0067, 'oas': 150},
            50: {'certain_losses': 7, 'possible_range': (10, 13), 'impossible': 20, 'obs': 0.0050, 'oas': 200},
            40: {'certain_losses': 9, 'possible_range': (13, 17), 'impossible': 25, 'obs': 0.0040, 'oas': 250},
            30: {'certain_losses': 12, 'possible_range': (17, 23), 'impossible': 39, 'obs': 0.0026, 'oas': 390},
            20: {'certain_losses': 16, 'possible_range': (24, 33), 'impossible': 52, 'obs': 0.0019, 'oas': 520}
        }
        
        self.current_regime = None
        self.var_metrics = {}
        self.expected_shortfall = {}
        self.position_sizing = {}
        
    def calculate_kelly_position_size(self, win_rate, avg_win, avg_loss, regime_adjustment=1.0):
        """
        Calculate optimal position size using Kelly Criterion with regime adjustments
        
        Parameters:
        -----------
        win_rate : float
            System accuracy (0.0 to 1.0)
        avg_win : float
            Average winning trade size
        avg_loss : float
            Average losing trade size
        regime_adjustment : float
            Adjustment factor based on current regime
            
        Returns:
        --------
        dict : Kelly position sizing recommendations
        """
        # Convert win_rate to percentage for table lookup
        accuracy_pct = int(win_rate * 100)
        
        # Find closest accuracy level in table
        available_accuracies = list(self.kelly_table.keys())
        closest_accuracy = min(available_accuracies, key=lambda x: abs(x - accuracy_pct))
        kelly_data = self.kelly_table[closest_accuracy]
        
        # Kelly Criterion formula: f* = (bp - q) / b
        # where b = odds received, p = probability of win, q = probability of loss
        b = avg_win / avg_loss  # odds received
        p = win_rate
        q = 1 - win_rate
        
        # Full Kelly
        full_kelly = (b * p - q) / b if b > 0 else 0
        
        # Conservative Kelly (1/4 Kelly)
        conservative_kelly = full_kelly * 0.25
        
        # Regime-adjusted Kelly
        regime_kelly = conservative_kelly * regime_adjustment
        
        # Ensure position size is within bounds
        regime_kelly = max(0.01, min(0.5, regime_kelly))  # Between 1% and 50%
        
        # Calculate consecutive loss expectations
        certain_losses = kelly_data['certain_losses']
        possible_min, possible_max = kelly_data['possible_range']
        impossible_losses = kelly_data['impossible']
        
        # Calculate required capital for worst-case scenario
        worst_case_capital = impossible_losses * avg_loss / regime_kelly
        
        # Calculate optimal account size based on OAS
        optimal_account_size = kelly_data['oas'] * avg_loss
        
        results = {
            'accuracy_used': closest_accuracy,
            'full_kelly': full_kelly,
            'conservative_kelly': conservative_kelly,
            'regime_adjusted_kelly': regime_kelly,
            'position_size_pct': regime_kelly * 100,
            'certain_consecutive_losses': certain_losses,
            'possible_consecutive_losses': (possible_min, possible_max),
            'impossible_consecutive_losses': impossible_losses,
            'worst_case_capital_required': worst_case_capital,
            'optimal_account_size': optimal_account_size,
            'kelly_data': kelly_data
        }
        
        return results
    
    def calculate_var_expected_shortfall(self, returns_data, confidence_levels=[0.95, 0.99], 
                                       horizon_days=1, regime_weights=None):
        """
        Calculate VAR and Expected Shortfall with regime-based adjustments
        
        Parameters:
        -----------
        returns_data : pd.Series
            Historical returns data
        confidence_levels : list
            Confidence levels for VAR calculation
        horizon_days : int
            Time horizon for VAR calculation
        regime_weights : dict, optional
            Regime-specific weights for regime-switching VAR
            
        Returns:
        --------
        dict : VAR and Expected Shortfall metrics
        """
        if regime_weights is None:
            # Default regime weights if not provided
            regime_weights = {
                'LOW_VOLATILITY': 0.8,
                'NORMAL_VOLATILITY': 1.0,
                'HIGH_VOLATILITY': 1.5
            }
        
        # Calculate basic VAR and ES
        var_metrics = {}
        es_metrics = {}
        
        for conf_level in confidence_levels:
            # Historical VAR
            var_hist = np.percentile(returns_data, (1 - conf_level) * 100)
            
            # Parametric VAR (assuming normal distribution)
            mean_return = returns_data.mean()
            std_return = returns_data.std()
            var_param = mean_return - norm.ppf(conf_level) * std_return
            
            # Expected Shortfall (Conditional VAR)
            threshold = np.percentile(returns_data, (1 - conf_level) * 100)
            es_hist = returns_data[returns_data <= threshold].mean()
            
            # Time horizon adjustment
            var_hist_horizon = var_hist * np.sqrt(horizon_days)
            var_param_horizon = var_param * np.sqrt(horizon_days)
            es_horizon = es_hist * np.sqrt(horizon_days)
            
            var_metrics[f'var_{conf_level:.0%}'] = {
                'historical': var_hist_horizon,
                'parametric': var_param_horizon,
                'horizon_days': horizon_days
            }
            
            es_metrics[f'es_{conf_level:.0%}'] = {
                'historical': es_horizon,
                'horizon_days': horizon_days
            }
        
        # Regime-adjusted VAR (if regime information available)
        if self.current_regime and self.current_regime in regime_weights:
            regime_multiplier = regime_weights[self.current_regime]
            
            for conf_level in confidence_levels:
                var_key = f'var_{conf_level:.0%}'
                es_key = f'es_{conf_level:.0%}'
                
                var_metrics[var_key]['regime_adjusted'] = (
                    var_metrics[var_key]['historical'] * regime_multiplier
                )
                es_metrics[es_key]['regime_adjusted'] = (
                    es_metrics[es_key]['historical'] * regime_multiplier
                )
        
        self.var_metrics = var_metrics
        self.expected_shortfall = es_metrics
        
        return {
            'var_metrics': var_metrics,
            'es_metrics': es_metrics,
            'regime_weights': regime_weights,
            'current_regime': self.current_regime
        }
    
    def calculate_consecutive_loss_risk(self, win_rate, max_trades=1000, confidence_level=0.95):
        """
        Calculate risk of consecutive losses using Monte Carlo simulation
        
        Parameters:
        -----------
        win_rate : float
            System win rate
        max_trades : int
            Maximum number of trades to simulate
        confidence_level : float
            Confidence level for risk calculation
            
        Returns:
        --------
        dict : Consecutive loss risk analysis
        """
        np.random.seed(42)  # For reproducible results
        
        # Monte Carlo simulation
        n_simulations = 10000
        max_consecutive_losses = []
        
        for _ in range(n_simulations):
            # Generate random trade outcomes
            trades = np.random.random(max_trades) < win_rate
            
            # Calculate consecutive losses
            consecutive_losses = 0
            max_consec = 0
            
            for trade in trades:
                if not trade:  # Loss
                    consecutive_losses += 1
                    max_consec = max(max_consec, consecutive_losses)
                else:  # Win
                    consecutive_losses = 0
            
            max_consecutive_losses.append(max_consec)
        
        # Calculate risk metrics
        max_consecutive_losses = np.array(max_consecutive_losses)
        
        # Percentile-based risk measures
        risk_95 = np.percentile(max_consecutive_losses, 95)
        risk_99 = np.percentile(max_consecutive_losses, 99)
        risk_max = np.max(max_consecutive_losses)
        
        # Probability of exceeding certain thresholds
        accuracy_pct = int(win_rate * 100)
        if accuracy_pct in self.kelly_table:
            impossible_threshold = self.kelly_table[accuracy_pct]['impossible']
            prob_exceed_impossible = (max_consecutive_losses > impossible_threshold).mean()
        else:
            prob_exceed_impossible = np.nan
        
        results = {
            'max_consecutive_losses_95pct': risk_95,
            'max_consecutive_losses_99pct': risk_99,
            'max_consecutive_losses_worst_case': risk_max,
            'prob_exceed_impossible': prob_exceed_impossible,
            'simulation_results': {
                'mean_max_consecutive': np.mean(max_consecutive_losses),
                'std_max_consecutive': np.std(max_consecutive_losses),
                'median_max_consecutive': np.median(max_consecutive_losses)
            }
        }
        
        return results
    
    def integrate_garch_regime_analysis(self, garch_analyzer, win_rate, avg_win, avg_loss):
        """
        Integrate GARCH regime analysis with Kelly Criterion and risk management
        
        Parameters:
        -----------
        garch_analyzer : GARCHAnalyzer
            Fitted GARCH model with regime detection
        win_rate : float
            System win rate
        avg_win : float
            Average winning trade
        avg_loss : float
            Average losing trade
            
        Returns:
        --------
        dict : Integrated risk management recommendations
        """
        # Get GARCH regime information
        regime_info = garch_analyzer.detect_volatility_regime()
        risk_metrics = garch_analyzer.calculate_vol_risk_metrics()
        
        self.current_regime = regime_info['regime']
        
        # Determine regime adjustment factor
        regime_adjustments = {
            'LOW_VOLATILITY': 1.2,    # Increase position size in low vol
            'NORMAL_VOLATILITY': 1.0,  # Standard position size
            'HIGH_VOLATILITY': 0.6     # Reduce position size in high vol
        }
        
        regime_adjustment = regime_adjustments.get(self.current_regime, 1.0)
        
        # Calculate Kelly position sizing with regime adjustment
        kelly_results = self.calculate_kelly_position_size(
            win_rate, avg_win, avg_loss, regime_adjustment
        )
        
        # Calculate VAR and Expected Shortfall
        returns_data = garch_analyzer.returns_data / 100  # Convert back to decimal
        var_es_results = self.calculate_var_expected_shortfall(returns_data)
        
        # Calculate consecutive loss risk
        consecutive_loss_risk = self.calculate_consecutive_loss_risk(win_rate)
        
        # Generate integrated recommendations
        recommendations = self._generate_integrated_recommendations(
            kelly_results, var_es_results, consecutive_loss_risk, regime_info, risk_metrics
        )
        
        return {
            'regime_analysis': regime_info,
            'kelly_position_sizing': kelly_results,
            'var_es_analysis': var_es_results,
            'consecutive_loss_risk': consecutive_loss_risk,
            'integrated_recommendations': recommendations,
            'risk_metrics': risk_metrics
        }
    
    def _generate_integrated_recommendations(self, kelly_results, var_es_results, 
                                           consecutive_loss_risk, regime_info, risk_metrics):
        """
        Generate integrated risk management recommendations
        """
        recommendations = {
            'position_sizing': {},
            'risk_limits': {},
            'regime_adaptations': {},
            'warnings': []
        }
        
        # Position sizing recommendations
        current_position_size = kelly_results['regime_adjusted_kelly']
        
        # Adjust based on VAR
        var_95 = var_es_results['var_metrics']['var_95%']['regime_adjusted']
        if abs(var_95) > 0.05:  # VAR > 5%
            position_size_adjustment = 0.8
            recommendations['warnings'].append('High VAR detected - reducing position size')
        else:
            position_size_adjustment = 1.0
        
        final_position_size = current_position_size * position_size_adjustment
        
        recommendations['position_sizing'] = {
            'recommended_position_size': final_position_size,
            'position_size_pct': final_position_size * 100,
            'kelly_based_size': kelly_results['regime_adjusted_kelly'],
            'var_adjustment': position_size_adjustment
        }
        
        # Risk limits based on consecutive loss analysis
        max_consecutive_losses = consecutive_loss_risk['max_consecutive_losses_95pct']
        account_risk_per_trade = 0.02  # 2% risk per trade
        
        max_trades_before_stop = int(1 / account_risk_per_trade)
        
        recommendations['risk_limits'] = {
            'max_consecutive_losses': max_consecutive_losses,
            'account_risk_per_trade': account_risk_per_trade,
            'max_trades_before_stop': max_trades_before_stop,
            'stop_loss_trigger': max_consecutive_losses * 0.8  # Conservative stop
        }
        
        # Regime-specific adaptations
        if regime_info['regime'] == 'HIGH_VOLATILITY':
            recommendations['regime_adaptations'] = {
                'strategy': 'DEFENSIVE',
                'position_sizing': 'REDUCE_BY_40%',
                'risk_management': 'TIGHTEN_STOPS',
                'recommended_actions': [
                    'Reduce position sizes by 40%',
                    'Use tighter stop losses',
                    'Consider hedging strategies',
                    'Monitor for regime transition'
                ]
            }
        elif regime_info['regime'] == 'LOW_VOLATILITY':
            recommendations['regime_adaptations'] = {
                'strategy': 'AGGRESSIVE',
                'position_sizing': 'INCREASE_BY_20%',
                'risk_management': 'STANDARD_STOPS',
                'recommended_actions': [
                    'Increase position sizes by 20%',
                    'Use standard stop losses',
                    'Consider premium selling strategies',
                    'Monitor for volatility expansion'
                ]
            }
        else:  # NORMAL_VOLATILITY
            recommendations['regime_adaptations'] = {
                'strategy': 'BALANCED',
                'position_sizing': 'STANDARD',
                'risk_management': 'STANDARD_STOPS',
                'recommended_actions': [
                    'Use standard position sizes',
                    'Maintain normal risk parameters',
                    'Monitor regime indicators',
                    'Prepare for regime changes'
                ]
            }
        
        # Additional warnings based on risk metrics
        if risk_metrics['vol_jump_frequency'] > 50:
            recommendations['warnings'].append('High volatility jump frequency - expect regime instability')
        
        if risk_metrics['current_vol_zscore'] > 2:
            recommendations['warnings'].append('Volatility >2 std devs above mean - extreme conditions')
        
        return recommendations
    
    def print_integrated_risk_summary(self, integrated_results):
        """
        Print comprehensive integrated risk management summary
        """
        print(f"\n{'='*80}")
        print("INTEGRATED RISK MANAGEMENT SUMMARY")
        print(f"{'='*80}")
        
        # Regime Analysis
        regime = integrated_results['regime_analysis']
        print(f"\n📊 REGIME ANALYSIS:")
        print(f"   Current Regime: {regime['regime']}")
        print(f"   Volatility: {regime['current_vol']:.1f}% (percentile: {regime['percentile']:.0%})")
        print(f"   Trend: {regime['trend']}")
        print(f"   Trading Implication: {regime['trading_implication']}")
        
        # Kelly Position Sizing
        kelly = integrated_results['kelly_position_sizing']
        print(f"\n💰 KELLY POSITION SIZING:")
        print(f"   System Accuracy: {kelly['accuracy_used']}%")
        print(f"   Full Kelly: {kelly['full_kelly']:.1%}")
        print(f"   Conservative Kelly: {kelly['conservative_kelly']:.1%}")
        print(f"   Regime-Adjusted Kelly: {kelly['regime_adjusted_kelly']:.1%}")
        print(f"   Final Position Size: {kelly['position_size_pct']:.1f}%")
        
        # Consecutive Loss Analysis
        consec_loss = integrated_results['consecutive_loss_risk']
        print(f"\n📉 CONSECUTIVE LOSS RISK:")
        print(f"   Certain Losses: {kelly['certain_consecutive_losses']}")
        print(f"   Possible Range: {kelly['possible_consecutive_losses']}")
        print(f"   Impossible Losses: {kelly['impossible_consecutive_losses']}")
        print(f"   95% Max Consecutive: {consec_loss['max_consecutive_losses_95pct']:.0f}")
        print(f"   99% Max Consecutive: {consec_loss['max_consecutive_losses_99pct']:.0f}")
        
        # VAR and Expected Shortfall
        var_es = integrated_results['var_es_analysis']
        print(f"\n⚠️ VAR & EXPECTED SHORTFALL:")
        for conf_level in ['95%', '99%']:
            var_key = f'var_{conf_level}'
            es_key = f'es_{conf_level}'
            
            if var_key in var_es['var_metrics']:
                var_val = var_es['var_metrics'][var_key]['regime_adjusted']
                es_val = var_es['es_metrics'][es_key]['regime_adjusted']
                print(f"   {conf_level} VAR: {var_val:.2%}")
                print(f"   {conf_level} ES: {es_val:.2%}")
        
        # Integrated Recommendations
        recs = integrated_results['integrated_recommendations']
        print(f"\n🎯 INTEGRATED RECOMMENDATIONS:")
        print(f"   Strategy: {recs['regime_adaptations']['strategy']}")
        print(f"   Position Sizing: {recs['regime_adaptations']['position_sizing']}")
        print(f"   Risk Management: {recs['regime_adaptations']['risk_management']}")
        
        print(f"\n📋 RECOMMENDED ACTIONS:")
        for action in recs['regime_adaptations']['recommended_actions']:
            print(f"   • {action}")
        
        if recs['warnings']:
            print(f"\n⚠️ RISK WARNINGS:")
            for warning in recs['warnings']:
                print(f"   • {warning}")
        
        print(f"\n{'='*80}")

# Example usage and testing
if __name__ == "__main__":
    print("🧪 Testing Advanced Risk Management")
    print("=" * 50)
    
    # Initialize risk manager
    risk_mgr = AdvancedRiskManager()
    
    # Test Kelly Criterion
    print("\n1. Testing Kelly Criterion...")
    kelly_results = risk_mgr.calculate_kelly_position_size(
        win_rate=0.65, avg_win=100, avg_loss=50
    )
    print(f"✅ Kelly calculation complete")
    print(f"   Position size: {kelly_results['position_size_pct']:.1f}%")
    
    # Test consecutive loss risk
    print("\n2. Testing Consecutive Loss Risk...")
    consec_risk = risk_mgr.calculate_consecutive_loss_risk(win_rate=0.65)
    print(f"✅ Consecutive loss analysis complete")
    print(f"   95% max consecutive losses: {consec_risk['max_consecutive_losses_95pct']:.0f}")
    
    # Test VAR calculation
    print("\n3. Testing VAR Calculation...")
    # Generate sample returns
    np.random.seed(42)
    sample_returns = np.random.normal(0.001, 0.02, 1000)
    var_results = risk_mgr.calculate_var_expected_shortfall(pd.Series(sample_returns))
    print(f"✅ VAR calculation complete")
    
    print(f"\n✅ Risk management testing complete!") 