"""
decision_engine/priority_scorer.py — Weighted Lane Priority Scorer

Computes a 0–1 normalized priority score per lane using:
    score = w1 * norm_count + w2 * (1 - norm_speed) + w3 * norm_wait

Where:
    norm_count: relative vehicle load (0 = empty, 1 = busiest lane)
    norm_speed: normalized avg speed (high speed → low urgency)
    norm_wait:  normalized waiting time (long wait → high urgency)
"""

from __future__ import annotations

from typing import Dict, List
from loguru import logger

import config
from data_models import LaneMetrics, LanePriorityScore


def _safe_normalize(values: Dict[str, float], invert: bool = False) -> Dict[str, float]:
    """Min-max normalize a dict of values. Optionally inverts (1 - x)."""
    if not values:
        return {}
    mn, mx = min(values.values()), max(values.values())
    span = mx - mn
    if span == 0:
        result = {k: 0.0 for k in values}
    else:
        result = {k: (v - mn) / span for k, v in values.items()}
    if invert:
        result = {k: 1.0 - v for k, v in result.items()}
    return result


class PriorityScorer:
    """
    Weighted fusion priority scorer for traffic lanes.

    Weights are loaded from config and must sum to 1.0 (validated at init).
    """

    def __init__(
        self,
        w_count: float = config.PRIORITY_WEIGHT_VEHICLE_COUNT,
        w_speed: float = config.PRIORITY_WEIGHT_INVERSE_SPEED,
        w_wait:  float = config.PRIORITY_WEIGHT_WAITING_TIME,
    ):
        total = w_count + w_speed + w_wait
        if abs(total - 1.0) > 1e-6:
            logger.warning(f"Priority weights sum to {total:.3f}, normalizing.")
            w_count /= total
            w_speed  /= total
            w_wait   /= total

        self.w_count = w_count
        self.w_speed = w_speed
        self.w_wait  = w_wait

    def compute(
        self,
        lane_metrics: Dict[str, LaneMetrics],
        waiting_times: Dict[str, float],
    ) -> List[LanePriorityScore]:
        """
        Compute priority scores for all lanes.

        Args:
            lane_metrics: {lane_id: LaneMetrics} from the current cycle.
            waiting_times: {lane_id: seconds_waiting} from WaitingTimeTracker.

        Returns:
            List of LanePriorityScore, sorted descending by score.
        """
        if not lane_metrics:
            return []

        raw_counts = {lid: lm.vehicle_count for lid, lm in lane_metrics.items()}
        raw_speeds = {lid: max(lm.avg_speed_kmh, 0.0) for lid, lm in lane_metrics.items()}
        raw_waits  = {lid: waiting_times.get(lid, 0.0) for lid in lane_metrics}

        norm_counts = _safe_normalize(raw_counts, invert=False)
        norm_speeds = _safe_normalize(raw_speeds,  invert=True)   # low speed → high score
        norm_waits  = _safe_normalize(raw_waits,   invert=False)

        scores: List[LanePriorityScore] = []
        for lane_id in lane_metrics:
            nc = norm_counts.get(lane_id, 0.0)
            ns = norm_speeds.get(lane_id, 0.0)
            nw = norm_waits.get(lane_id, 0.0)

            score = self.w_count * nc + self.w_speed * ns + self.w_wait * nw
            reasoning = (
                f"count_component={nc:.3f}(×{self.w_count}) "
                f"speed_component={ns:.3f}(×{self.w_speed}) "
                f"wait_component={nw:.3f}(×{self.w_wait}) "
                f"→ score={score:.4f}"
            )

            scores.append(LanePriorityScore(
                lane_id=lane_id,
                score=round(score, 4),
                vehicle_score=round(nc, 4),
                speed_score=round(ns, 4),
                wait_score=round(nw, 4),
                waiting_time_seconds=raw_waits.get(lane_id, 0.0),
                reasoning=reasoning,
            ))

        scores.sort(key=lambda s: s.score, reverse=True)
        return scores
