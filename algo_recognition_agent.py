"""
Algo Recognition Agent - Elite Market Intelligence Layer

This agent detects and analyzes algorithmic trading patterns in real-time,
giving retail traders institutional-grade market awareness to compete
effectively in an algo-dominated market.

Key Capabilities:
- Momentum Algorithm Detection
- Mean Reversion Algorithm Detection  
- Market Making Algorithm Detection
- Arbitrage Algorithm Detection
- Retail Opportunity Identification
- Risk Assessment for Algo Activity
"""

import time
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)

class AlgoType(Enum):
    MOMENTUM = "momentum"
    MEAN_REVERSION = "mean_reversion"
    MARKET_MAKING = "market_making"
    ARBITRAGE = "arbitrage"
    SWEEP = "sweep"
    ICEBERG = "iceberg"
    SPOOFING = "spoofing"

@dataclass
class AlgoPattern:
    type: AlgoType
    confidence: float
    strength: float
    duration: float
    volume_impact: float
    price_impact: float
    retail_opportunity: bool
    risk_level: str
    description: str

@dataclass
class AlgoAnalysis:
    patterns: List[AlgoPattern]
    dominant_algo: Optional[AlgoType]
    market_regime: str
    retail_opportunities: List[Dict[str, Any]]
    risk_assessment: Dict[str, Any]
    confidence: float
    timestamp: float

class AlgoRecognitionAgent:
    """
    Elite Algo Recognition Agent
    
    Detects and analyzes algorithmic trading patterns to give retail traders
    institutional-grade market awareness and competitive advantage.
    """
    
    def __init__(self):
        self.pattern_detectors = {
            AlgoType.MOMENTUM: self._detect_momentum_algo,
            AlgoType.MEAN_REVERSION: self._detect_mean_reversion_algo,
            AlgoType.MARKET_MAKING: self._detect_market_making_algo,
            AlgoType.ARBITRAGE: self._detect_arbitrage_algo,
            AlgoType.SWEEP: self._detect_sweep_algo,
            AlgoType.ICEBERG: self._detect_iceberg_algo,
            AlgoType.SPOOFING: self._detect_spoofing_algo
        }
        
        # Algo detection thresholds - lowered for live market data
        self.thresholds = {
            'momentum_volume_spike': 1.1,  # 1.1x normal volume (lowered for live data)
            'momentum_price_acceleration': 0.01,  # 0.01% price move (lowered for live data)
            'mean_reversion_deviation': 0.3,  # 0.3 standard deviations (lowered for live data)
            'market_making_spread': 0.01,  # 0.01% spread (lowered for live data)
            'arbitrage_price_diff': 0.005,  # 0.005% price difference (lowered for live data)
            'sweep_size_threshold': 100,  # 100 shares (lowered for live data)
            'iceberg_hidden_ratio': 0.3,  # 30% hidden (lowered for live data)
            'spoofing_cancel_ratio': 0.4  # 40% cancellation rate (lowered for live data)
        }
        
        # Market regime detection
        self.regime_indicators = {
            'trending': ['momentum', 'sweep'],
            'ranging': ['mean_reversion', 'market_making'],
            'volatile': ['arbitrage', 'spoofing'],
            'calm': ['market_making', 'iceberg']
        }

    def analyze(self, symbol: str, trades: List[Dict], l2_data: Optional[Dict] = None) -> AlgoAnalysis:
        """
        Main analysis function - detects algo patterns and identifies retail opportunities
        """
        try:
            # Detect all algo patterns
            patterns = []
            for algo_type, detector in self.pattern_detectors.items():
                pattern = detector(trades, l2_data)
                if pattern:
                    patterns.append(pattern)
            
            # Determine dominant algo type
            dominant_algo = self._determine_dominant_algo(patterns)
            
            # Classify market regime
            market_regime = self._classify_market_regime(patterns)
            
            # Find retail opportunities
            retail_opportunities = self._find_retail_opportunities(patterns, market_regime)
            
            # Assess risks
            risk_assessment = self._assess_risks(patterns, retail_opportunities)
            
            # Calculate overall confidence
            confidence = self._calculate_confidence(patterns)
            
            return AlgoAnalysis(
                patterns=patterns,
                dominant_algo=dominant_algo,
                market_regime=market_regime,
                retail_opportunities=retail_opportunities,
                risk_assessment=risk_assessment,
                confidence=confidence,
                timestamp=time.time()
            )
            
        except Exception as e:
            logger.error(f"Algo recognition error for {symbol}: {e}")
            return AlgoAnalysis(
                patterns=[],
                dominant_algo=None,
                market_regime="unknown",
                retail_opportunities=[],
                risk_assessment={"error": str(e)},
                confidence=0.0,
                timestamp=time.time()
            )

    def _detect_momentum_algo(self, trades: List[Dict], l2_data: Optional[Dict] = None) -> Optional[AlgoPattern]:
        """Detect momentum algorithm patterns"""
        if len(trades) < 3:  # Lowered threshold for live data
            return None
            
        # Calculate volume and price metrics
        volumes = [t.get('size', 0) for t in trades[-20:]]
        prices = [t.get('price', 0) for t in trades[-20:]]
        
        if not volumes or not prices:
            return None
            
        # Volume spike detection
        avg_volume = np.mean(volumes[:-5]) if len(volumes) > 5 else np.mean(volumes)
        recent_volume = np.mean(volumes[-5:]) if len(volumes) >= 5 else np.mean(volumes)
        volume_ratio = recent_volume / avg_volume if avg_volume > 0 else 1.0
        
        # Price acceleration detection
        price_changes = np.diff(prices)
        price_acceleration = np.mean(np.abs(price_changes[-5:])) if len(price_changes) >= 5 else 0
        
        # Momentum criteria
        if (volume_ratio > self.thresholds['momentum_volume_spike'] and 
            price_acceleration > self.thresholds['momentum_price_acceleration']):
            
            confidence = min(0.9, (volume_ratio - 1.0) * 0.3 + (price_acceleration * 100))
            strength = min(1.0, volume_ratio * 0.5)
            
            return AlgoPattern(
                type=AlgoType.MOMENTUM,
                confidence=confidence,
                strength=strength,
                duration=len(trades) * 0.1,  # Approximate duration in seconds
                volume_impact=volume_ratio,
                price_impact=price_acceleration,
                retail_opportunity=True,  # Momentum often creates retail opportunities
                risk_level="medium",
                description=f"Momentum algo detected: {volume_ratio:.1f}x volume spike, {price_acceleration:.2f}% price acceleration"
            )
        
        return None

    def _detect_mean_reversion_algo(self, trades: List[Dict], l2_data: Optional[Dict] = None) -> Optional[AlgoPattern]:
        """Detect mean reversion algorithm patterns"""
        if len(trades) < 20:
            return None
            
        prices = [t.get('price', 0) for t in trades[-30:]]
        if not prices or len(prices) < 10:
            return None
            
        # Calculate price deviation from mean
        mean_price = np.mean(prices)
        std_price = np.std(prices)
        current_price = prices[-1]
        
        if std_price == 0:
            return None
            
        deviation = abs(current_price - mean_price) / std_price
        
        # Mean reversion criteria
        if deviation > self.thresholds['mean_reversion_deviation']:
            confidence = min(0.9, deviation / 3.0)  # Normalize to 0-0.9
            strength = min(1.0, deviation / 2.0)
            
            return AlgoPattern(
                type=AlgoType.MEAN_REVERSION,
                confidence=confidence,
                strength=strength,
                duration=len(trades) * 0.1,
                volume_impact=1.0,  # Mean reversion doesn't typically spike volume
                price_impact=deviation,
                retail_opportunity=True,  # Mean reversion creates pullback opportunities
                risk_level="low",
                description=f"Mean reversion algo detected: {deviation:.1f}σ deviation from mean"
            )
        
        return None

    def _detect_market_making_algo(self, trades: List[Dict], l2_data: Optional[Dict] = None) -> Optional[AlgoPattern]:
        """Detect market making algorithm patterns"""
        if len(trades) < 15:
            return None
            
        # Analyze trade patterns for market making characteristics
        buy_trades = [t for t in trades[-15:] if t.get('side') == 'B']
        sell_trades = [t for t in trades[-15:] if t.get('side') == 'S']
        
        if not buy_trades or not sell_trades:
            return None
            
        # Check for alternating buy/sell pattern
        sides = [t.get('side') for t in trades[-15:]]
        alternations = sum(1 for i in range(1, len(sides)) if sides[i] != sides[i-1])
        alternation_ratio = alternations / (len(sides) - 1) if len(sides) > 1 else 0
        
        # Check for consistent size patterns
        buy_sizes = [t.get('size', 0) for t in buy_trades]
        sell_sizes = [t.get('size', 0) for t in sell_trades]
        
        size_consistency = 1.0 - (np.std(buy_sizes) / np.mean(buy_sizes)) if buy_sizes and np.mean(buy_sizes) > 0 else 0
        size_consistency += 1.0 - (np.std(sell_sizes) / np.mean(sell_sizes)) if sell_sizes and np.mean(sell_sizes) > 0 else 0
        size_consistency /= 2
        
        # Market making criteria
        if alternation_ratio > 0.6 and size_consistency > 0.7:
            confidence = (alternation_ratio + size_consistency) / 2
            strength = min(1.0, confidence * 1.2)
            
            return AlgoPattern(
                type=AlgoType.MARKET_MAKING,
                confidence=confidence,
                strength=strength,
                duration=len(trades) * 0.1,
                volume_impact=1.0,  # Market making maintains consistent volume
                price_impact=0.1,  # Low price impact
                retail_opportunity=False,  # Market making doesn't create obvious opportunities
                risk_level="low",
                description=f"Market making algo detected: {alternation_ratio:.1%} alternation, {size_consistency:.1%} size consistency"
            )
        
        return None

    def _detect_arbitrage_algo(self, trades: List[Dict], l2_data: Optional[Dict] = None) -> Optional[AlgoPattern]:
        """Detect arbitrage algorithm patterns"""
        if len(trades) < 10:
            return None
            
        # Look for rapid price corrections (arbitrage opportunities)
        prices = [t.get('price', 0) for t in trades[-15:]]
        if not prices or len(prices) < 5:
            return None
            
        # Calculate price volatility and mean reversion
        price_changes = np.diff(prices)
        volatility = np.std(price_changes)
        mean_reversion = np.mean(np.abs(price_changes))
        
        # Arbitrage criteria (rapid corrections)
        if volatility > 0.1 and mean_reversion > 0.05:  # High volatility with corrections
            confidence = min(0.9, volatility * 10)
            strength = min(1.0, mean_reversion * 20)
            
            return AlgoPattern(
                type=AlgoType.ARBITRAGE,
                confidence=confidence,
                strength=strength,
                duration=len(trades) * 0.1,
                volume_impact=1.5,  # Arbitrage can increase volume
                price_impact=volatility,
                retail_opportunity=True,  # Arbitrage creates price inefficiencies
                risk_level="high",
                description=f"Arbitrage algo detected: {volatility:.3f} volatility, {mean_reversion:.3f} mean reversion"
            )
        
        return None

    def _detect_sweep_algo(self, trades: List[Dict], l2_data: Optional[Dict] = None) -> Optional[AlgoPattern]:
        """Detect sweep algorithm patterns (large orders hitting multiple levels)"""
        if len(trades) < 5:
            return None
            
        # Look for large trades that could be sweeps
        recent_trades = trades[-10:]
        large_trades = [t for t in recent_trades if t.get('size', 0) > self.thresholds['sweep_size_threshold']]
        
        if len(large_trades) >= 2:  # Multiple large trades suggest sweeping
            total_size = sum(t.get('size', 0) for t in large_trades)
            avg_size = total_size / len(large_trades)
            
            confidence = min(0.9, len(large_trades) / 5.0)
            strength = min(1.0, avg_size / 2000)  # Normalize to 2000 share threshold
            
            return AlgoPattern(
                type=AlgoType.SWEEP,
                confidence=confidence,
                strength=strength,
                duration=len(large_trades) * 0.1,
                volume_impact=2.0,  # Sweeps significantly impact volume
                price_impact=0.5,  # Sweeps can move price
                retail_opportunity=True,  # Sweeps create momentum opportunities
                risk_level="medium",
                description=f"Sweep algo detected: {len(large_trades)} large trades, avg size {avg_size:.0f}"
            )
        
        return None

    def _detect_iceberg_algo(self, trades: List[Dict], l2_data: Optional[Dict] = None) -> Optional[AlgoPattern]:
        """Detect iceberg algorithm patterns (hidden large orders)"""
        if len(trades) < 20:
            return None
            
        # Look for consistent size patterns that might indicate hidden orders
        sizes = [t.get('size', 0) for t in trades[-20:]]
        if not sizes:
            return None
            
        # Check for size consistency (icebergs often use consistent sizes)
        size_std = np.std(sizes)
        size_mean = np.mean(sizes)
        size_consistency = 1.0 - (size_std / size_mean) if size_mean > 0 else 0
        
        # Check for size distribution (icebergs might have bimodal distribution)
        size_hist, _ = np.histogram(sizes, bins=5)
        size_distribution = np.max(size_hist) / len(sizes)
        
        # Iceberg criteria
        if size_consistency > 0.8 and size_distribution > 0.4:
            confidence = (size_consistency + size_distribution) / 2
            strength = min(1.0, confidence * 1.1)
            
            return AlgoPattern(
                type=AlgoType.ICEBERG,
                confidence=confidence,
                strength=strength,
                duration=len(trades) * 0.1,
                volume_impact=1.2,  # Icebergs maintain steady volume
                price_impact=0.2,  # Low price impact
                retail_opportunity=False,  # Icebergs are hard to exploit
                risk_level="low",
                description=f"Iceberg algo detected: {size_consistency:.1%} size consistency, {size_distribution:.1%} distribution"
            )
        
        return None

    def _detect_spoofing_algo(self, trades: List[Dict], l2_data: Optional[Dict] = None) -> Optional[AlgoPattern]:
        """Detect spoofing algorithm patterns (fake orders)"""
        if len(trades) < 30:
            return None
            
        # Look for rapid order placement and cancellation patterns
        # This is simplified - real spoofing detection would need L2 data
        recent_trades = trades[-30:]
        
        # Check for rapid price reversals (potential spoofing)
        prices = [t.get('price', 0) for t in recent_trades]
        if not prices or len(prices) < 10:
            return None
            
        price_changes = np.diff(prices)
        reversals = sum(1 for i in range(1, len(price_changes)) 
                       if (price_changes[i] > 0) != (price_changes[i-1] > 0))
        
        reversal_ratio = reversals / (len(price_changes) - 1) if len(price_changes) > 1 else 0
        
        # Spoofing criteria (high reversal rate)
        if reversal_ratio > 0.7:
            confidence = min(0.9, reversal_ratio)
            strength = min(1.0, reversal_ratio * 1.2)
            
            return AlgoPattern(
                type=AlgoType.SPOOFING,
                confidence=confidence,
                strength=strength,
                duration=len(trades) * 0.1,
                volume_impact=1.0,  # Spoofing doesn't increase volume
                price_impact=0.3,  # Moderate price impact
                retail_opportunity=False,  # Spoofing is dangerous for retail
                risk_level="high",
                description=f"Spoofing algo detected: {reversal_ratio:.1%} price reversal rate"
            )
        
        return None

    def _determine_dominant_algo(self, patterns: List[AlgoPattern]) -> Optional[AlgoType]:
        """Determine the dominant algorithm type based on patterns"""
        if not patterns:
            return None
            
        # Find pattern with highest confidence and strength
        best_pattern = max(patterns, key=lambda p: p.confidence * p.strength)
        return best_pattern.type

    def _classify_market_regime(self, patterns: List[AlgoPattern]) -> str:
        """Classify the current market regime based on detected patterns"""
        if not patterns:
            return "unknown"
            
        pattern_types = [p.type.value for p in patterns]
        
        # Count pattern types
        regime_scores = {}
        for regime, indicators in self.regime_indicators.items():
            score = sum(1 for indicator in indicators if indicator in pattern_types)
            regime_scores[regime] = score
        
        # Return regime with highest score
        return max(regime_scores, key=regime_scores.get) if regime_scores else "unknown"

    def _find_retail_opportunities(self, patterns: List[AlgoPattern], market_regime: str) -> List[Dict[str, Any]]:
        """Find retail trading opportunities based on algo patterns"""
        opportunities = []
        
        for pattern in patterns:
            if pattern.retail_opportunity:
                opportunity = {
                    "type": pattern.type.value,
                    "confidence": pattern.confidence,
                    "strength": pattern.strength,
                    "description": pattern.description,
                    "recommended_action": self._get_recommended_action(pattern, market_regime),
                    "risk_level": pattern.risk_level,
                    "timeframe": "short" if pattern.duration < 60 else "medium"
                }
                opportunities.append(opportunity)
        
        return opportunities

    def _get_recommended_action(self, pattern: AlgoPattern, market_regime: str) -> str:
        """Get recommended retail action based on pattern and regime"""
        if pattern.type == AlgoType.MOMENTUM:
            return "Follow momentum - enter on pullbacks"
        elif pattern.type == AlgoType.MEAN_REVERSION:
            return "Fade the move - look for reversals"
        elif pattern.type == AlgoType.ARBITRAGE:
            return "Wait for price inefficiency to resolve"
        elif pattern.type == AlgoType.SWEEP:
            return "Ride the momentum wave"
        elif pattern.type == AlgoType.SPOOFING:
            return "Avoid - high risk of manipulation"
        else:
            return "Monitor for better opportunities"

    def _assess_risks(self, patterns: List[AlgoPattern], opportunities: List[Dict]) -> Dict[str, Any]:
        """Assess risks associated with detected patterns"""
        if not patterns:
            return {"overall_risk": "low", "risks": []}
        
        risks = []
        high_risk_patterns = [p for p in patterns if p.risk_level == "high"]
        medium_risk_patterns = [p for p in patterns if p.risk_level == "medium"]
        
        if high_risk_patterns:
            risks.append({
                "type": "high_risk_algos",
                "description": f"{len(high_risk_patterns)} high-risk algorithms detected",
                "recommendation": "Reduce position size or avoid trading"
            })
        
        if medium_risk_patterns:
            risks.append({
                "type": "medium_risk_algos", 
                "description": f"{len(medium_risk_patterns)} medium-risk algorithms detected",
                "recommendation": "Trade with caution and tight stops"
            })
        
        # Overall risk assessment
        if high_risk_patterns:
            overall_risk = "high"
        elif medium_risk_patterns:
            overall_risk = "medium"
        else:
            overall_risk = "low"
        
        return {
            "overall_risk": overall_risk,
            "risks": risks,
            "risk_score": len(high_risk_patterns) * 3 + len(medium_risk_patterns) * 1
        }

    def _calculate_confidence(self, patterns: List[AlgoPattern]) -> float:
        """Calculate overall confidence in the analysis"""
        if not patterns:
            return 0.0
        
        # Weighted average of pattern confidences
        total_confidence = sum(p.confidence * p.strength for p in patterns)
        total_weight = sum(p.strength for p in patterns)
        
        return total_confidence / total_weight if total_weight > 0 else 0.0
