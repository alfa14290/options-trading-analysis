# integrated_analysis.py
"""
Integrated Analysis System
Combines GARCH regimes, Kelly Criterion, VAR, and Expected Shortfall
"""

import pandas as pd
import numpy as np
from core.data_manager import DataManager
from models.garch_models import GARCHAnalyzer
from options.options_data import OptionsDataHandler
from risk_management import AdvancedRiskManager
import warnings
warnings.filterwarnings('ignore')

class IntegratedAnalysisSystem:
    """
    Complete integrated analysis system combining:
    - Market data and regime detection
    - Kelly Criterion money management
    - VAR and Expected Shortfall
    - Options sentiment analysis
    """
    
    def __init__(self):
        self.data_manager = DataManager()
        self.garch_analyzer = GARCHAnalyzer()
        self.options_handler = None
        self.risk_manager = AdvancedRiskManager()
        self.analysis_results = {}
        
    def run_complete_analysis(self, ticker, win_rate, avg_win, avg_loss, 
                            start_date=None, end_date=None, period="2y"):
        """
        Run complete integrated analysis
        
        Parameters:
        -----------
        ticker : str
            Ticker symbol
        win_rate : float
            System win rate (0.0 to 1.0)
        avg_win : float
            Average winning trade size
        avg_loss : float
            Average losing trade size
        start_date, end_date, period : str
            Data parameters
            
        Returns:
        --------
        dict : Complete analysis results
        """
        print(f"🚀 Starting Integrated Analysis for {ticker}")
        print(f"{'='*60}")
        
        # Step 1: Fetch and prepare market data
        print(f"\n📊 Step 1: Fetching Market Data...")
        market_data = self.data_manager.fetch_market_data(ticker, start_date, end_date, period)
        
        if market_data is None:
            print(f"❌ Failed to fetch market data for {ticker}")
            return None
        
        returns_data = self.data_manager.get_returns_data()
        
        # Step 2: GARCH regime analysis
        print(f"\n🔬 Step 2: GARCH Regime Analysis...")
        garch_models = self.garch_analyzer.fit_garch_models(returns_data['daily']['log'])
        
        if garch_models is None:
            print(f"❌ GARCH model fitting failed")
            return None
        
        # Generate volatility forecasts
        volatility_forecast = self.garch_analyzer.generate_volatility_forecast(horizon=30)
        
        # Step 3: Options analysis (if available)
        print(f"\n📈 Step 3: Options Analysis...")
        try:
            self.options_handler = OptionsDataHandler(ticker, self.data_manager.get_current_price())
            options_chains = self.options_handler.fetch_options_chains()
            
            if options_chains:
                iv_analysis = self.options_handler.analyze_iv_term_structure()
                skew_analysis = self.options_handler.analyze_volatility_skew()
                flow_analysis = self.options_handler.analyze_options_flow()
            else:
                iv_analysis = skew_analysis = flow_analysis = None
                print(f"ℹ️ Options data not available for {ticker}")
                
        except Exception as e:
            print(f"⚠️ Options analysis failed: {e}")
            iv_analysis = skew_analysis = flow_analysis = None
        
        # Step 4: Integrated risk management
        print(f"\n💰 Step 4: Integrated Risk Management...")
        integrated_risk = self.risk_manager.integrate_garch_regime_analysis(
            self.garch_analyzer, win_rate, avg_win, avg_loss
        )
        
        # Step 5: Generate comprehensive recommendations
        print(f"\n🎯 Step 5: Generating Recommendations...")
        recommendations = self._generate_comprehensive_recommendations(
            integrated_risk, iv_analysis, skew_analysis, flow_analysis
        )
        
        # Compile results
        self.analysis_results = {
            'ticker': ticker,
            'market_data': market_data,
            'returns_data': returns_data,
            'garch_analysis': {
                'models': garch_models,
                'forecast': volatility_forecast,
                'regime': self.garch_analyzer.detect_volatility_regime(),
                'risk_metrics': self.garch_analyzer.calculate_vol_risk_metrics()
            },
            'options_analysis': {
                'iv_term_structure': iv_analysis,
                'skew_analysis': skew_analysis,
                'flow_analysis': flow_analysis
            },
            'risk_management': integrated_risk,
            'recommendations': recommendations
        }
        
        # Print comprehensive summary
        self._print_comprehensive_summary()
        
        return self.analysis_results
    
    def _generate_comprehensive_recommendations(self, integrated_risk, iv_analysis, 
                                              skew_analysis, flow_analysis):
        """
        Generate comprehensive trading recommendations
        """
        recommendations = {
            'position_sizing': {},
            'strategy_selection': {},
            'risk_management': {},
            'regime_adaptations': {},
            'options_strategies': {},
            'warnings': []
        }
        
        # Position sizing from integrated risk analysis
        risk_recs = integrated_risk['integrated_recommendations']
        recommendations['position_sizing'] = risk_recs['position_sizing']
        recommendations['risk_management'] = risk_recs['risk_limits']
        recommendations['regime_adaptations'] = risk_recs['regime_adaptations']
        recommendations['warnings'] = risk_recs['warnings']
        
        # Strategy selection based on regime
        regime = integrated_risk['regime_analysis']['regime']
        regime_trend = integrated_risk['regime_analysis']['trend']
        
        if regime == 'LOW_VOLATILITY':
            if regime_trend == 'STABLE':
                recommendations['strategy_selection'] = {
                    'primary_strategy': 'PREMIUM_SELLING',
                    'secondary_strategies': ['IRON_CONDOR', 'SHORT_STRANGLE', 'COVERED_CALLS'],
                    'rationale': 'Low volatility regime with stable trend - optimal for premium selling'
                }
            else:
                recommendations['strategy_selection'] = {
                    'primary_strategy': 'CALENDAR_SPREADS',
                    'secondary_strategies': ['DIAGONAL_SPREADS', 'BUTTERFLY_SPREADS'],
                    'rationale': 'Low volatility with changing trend - use time decay strategies'
                }
                
        elif regime == 'HIGH_VOLATILITY':
            if regime_trend == 'INCREASING':
                recommendations['strategy_selection'] = {
                    'primary_strategy': 'LONG_VOLATILITY',
                    'secondary_strategies': ['LONG_STRADDLE', 'LONG_STRANGLE', 'VOLATILITY_ETFS'],
                    'rationale': 'High volatility regime with increasing trend - buy volatility'
                }
            else:
                recommendations['strategy_selection'] = {
                    'primary_strategy': 'FADE_VOLATILITY',
                    'secondary_strategies': ['SHORT_VOLATILITY', 'IRON_BUTTERFLY'],
                    'rationale': 'High volatility with decreasing trend - fade volatility expansion'
                }
        else:  # NORMAL_VOLATILITY
            recommendations['strategy_selection'] = {
                'primary_strategy': 'BALANCED_APPROACH',
                'secondary_strategies': ['DELTA_NEUTRAL', 'RATIO_SPREADS', 'COLLARS'],
                'rationale': 'Normal volatility regime - use balanced strategies'
            }
        
        # Options-specific strategies based on IV analysis
        if iv_analysis:
            if iv_analysis['shape'] == 'CONTANGO':
                recommendations['options_strategies']['term_structure'] = {
                    'strategy': 'CALENDAR_SPREADS',
                    'rationale': 'Long-term IV > Short-term IV',
                    'implementation': 'Sell short-term, buy long-term options'
                }
            elif iv_analysis['shape'] == 'BACKWARDATION':
                recommendations['options_strategies']['term_structure'] = {
                    'strategy': 'REVERSE_CALENDAR',
                    'rationale': 'Short-term IV > Long-term IV',
                    'implementation': 'Buy short-term, sell long-term options'
                }
        
        if skew_analysis:
            # Find dominant skew pattern
            dominant_skew = max(skew_analysis.items(), key=lambda x: x[1]['dte'])
            if dominant_skew[1]['skew_type'] == 'PUT_SKEW':
                recommendations['options_strategies']['skew'] = {
                    'strategy': 'PUT_SPREAD_SALES',
                    'rationale': 'Elevated put IV - sell rich downside protection',
                    'implementation': 'Sell put spreads, especially OTM puts'
                }
            elif dominant_skew[1]['skew_type'] == 'CALL_SKEW':
                recommendations['options_strategies']['skew'] = {
                    'strategy': 'CALL_SPREAD_SALES',
                    'rationale': 'Elevated call IV - sell rich upside protection',
                    'implementation': 'Sell call spreads, especially OTM calls'
                }
        
        return recommendations
    
    def _print_comprehensive_summary(self):
        """
        Print comprehensive analysis summary
        """
        print(f"\n{'='*80}")
        print("COMPREHENSIVE INTEGRATED ANALYSIS SUMMARY")
        print(f"{'='*80}")
        
        # Market Overview
        ticker = self.analysis_results['ticker']
        market_data = self.analysis_results['market_data']
        current_price = market_data['Close'].iloc[-1]
        
        print(f"\n📊 MARKET OVERVIEW: {ticker}")
        print(f"   Current Price: ${current_price:,.2f}")
        print(f"   Data Period: {market_data.index[0].date()} to {market_data.index[-1].date()}")
        print(f"   Total Observations: {len(market_data):,}")
        
        # GARCH Analysis Summary
        garch_analysis = self.analysis_results['garch_analysis']
        regime = garch_analysis['regime']
        
        print(f"\n🔬 GARCH REGIME ANALYSIS:")
        print(f"   Current Regime: {regime['regime']}")
        print(f"   Volatility: {regime['current_vol']:.1f}% (percentile: {regime['percentile']:.0%})")
        print(f"   Trend: {regime['trend']}")
        print(f"   Best Model: {self.garch_analyzer.best_model['params'][0]}")
        
        # Risk Management Summary
        risk_mgmt = self.analysis_results['risk_management']
        kelly = risk_mgmt['kelly_position_sizing']
        
        print(f"\n💰 RISK MANAGEMENT:")
        print(f"   Kelly Position Size: {kelly['position_size_pct']:.1f}%")
        print(f"   Certain Consecutive Losses: {kelly['certain_consecutive_losses']}")
        print(f"   Impossible Consecutive Losses: {kelly['impossible_consecutive_losses']}")
        
        # Strategy Recommendations
        recs = self.analysis_results['recommendations']
        
        print(f"\n🎯 STRATEGY RECOMMENDATIONS:")
        print(f"   Primary Strategy: {recs['strategy_selection']['primary_strategy']}")
        print(f"   Rationale: {recs['strategy_selection']['rationale']}")
        
        print(f"\n📋 SECONDARY STRATEGIES:")
        for strategy in recs['strategy_selection']['secondary_strategies']:
            print(f"   • {strategy}")
        
        # Options Strategies
        if recs['options_strategies']:
            print(f"\n📈 OPTIONS STRATEGIES:")
            for category, strategy_info in recs['options_strategies'].items():
                print(f"   {category.title()}: {strategy_info['strategy']}")
                print(f"     Rationale: {strategy_info['rationale']}")
        
        # Risk Warnings
        if recs['warnings']:
            print(f"\n⚠️ RISK WARNINGS:")
            for warning in recs['warnings']:
                print(f"   • {warning}")
        
        # Regime Adaptations
        regime_adapts = recs['regime_adaptations']
        print(f"\n🔄 REGIME ADAPTATIONS:")
        print(f"   Strategy: {regime_adapts['strategy']}")
        print(f"   Position Sizing: {regime_adapts['position_sizing']}")
        print(f"   Risk Management: {regime_adapts['risk_management']}")
        
        print(f"\n📋 RECOMMENDED ACTIONS:")
        for action in regime_adapts['recommended_actions']:
            print(f"   • {action}")
        
        print(f"\n{'='*80}")
    
    def get_quick_recommendations(self):
        """
        Get quick summary of key recommendations
        """
        if not self.analysis_results:
            return None
        
        recs = self.analysis_results['recommendations']
        regime = self.analysis_results['garch_analysis']['regime']
        kelly = self.analysis_results['risk_management']['kelly_position_sizing']
        
        return {
            'ticker': self.analysis_results['ticker'],
            'regime': regime['regime'],
            'position_size': f"{kelly['position_size_pct']:.1f}%",
            'primary_strategy': recs['strategy_selection']['primary_strategy'],
            'max_consecutive_losses': kelly['impossible_consecutive_losses'],
            'risk_level': 'HIGH' if regime['regime'] == 'HIGH_VOLATILITY' else 'LOW' if regime['regime'] == 'LOW_VOLATILITY' else 'MEDIUM'
        }

# Example usage
def run_example_analysis():
    """
    Example of running complete integrated analysis
    """
    print("🧪 Running Example Integrated Analysis")
    print("=" * 50)
    
    # Initialize system
    analysis_system = IntegratedAnalysisSystem()
    
    # Example parameters (you would get these from your trading system)
    ticker = "SPY"  # S&P 500 ETF
    win_rate = 0.65  # 65% win rate
    avg_win = 100   # $100 average win
    avg_loss = 50   # $50 average loss
    
    # Run complete analysis
    results = analysis_system.run_complete_analysis(
        ticker=ticker,
        win_rate=win_rate,
        avg_win=avg_win,
        avg_loss=avg_loss,
        period="1y"  # 1 year of data
    )
    
    if results:
        # Get quick recommendations
        quick_recs = analysis_system.get_quick_recommendations()
        print(f"\n🚀 QUICK RECOMMENDATIONS:")
        print(f"   Ticker: {quick_recs['ticker']}")
        print(f"   Regime: {quick_recs['regime']}")
        print(f"   Position Size: {quick_recs['position_size']}")
        print(f"   Strategy: {quick_recs['primary_strategy']}")
        print(f"   Risk Level: {quick_recs['risk_level']}")
        print(f"   Max Consecutive Losses: {quick_recs['max_consecutive_losses']}")
        
        print(f"\n✅ Analysis complete!")
        return results
    else:
        print(f"❌ Analysis failed")
        return None

if __name__ == "__main__":
    run_example_analysis() 