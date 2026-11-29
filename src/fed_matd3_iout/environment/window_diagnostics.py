"""OBSERVATIONAL per-AUV window counters for the relevance-evidence diagnostic.  Nothing here is read by any dynamics, reward, policy,
relevance or aggregation code; it only counts what the environment already does.  A window is the span between two ``take`` calls of the
same AUV (i.e. between two update creations).  Counters are "fresh": statistics handed back by a rejected/expired update are NOT added
here (they live in ``MultiAUVIoUTEnv.win``), so these numbers describe only the time since the AUV's previous update was created.

  fresh_steps                  environment steps in the window
  fresh_coll_mbit              Mbit collected by this AUV in the window (== part of stats['coll_mbit']; the stats value additionally holds returned mass)
  fresh_owned_overflow_mbit    overflow Mbit at sensors this AUV owned (== part of stats['owned_loss_mbit'])
  total_overflow_mbit          overflow Mbit over ALL sensors of the network accumulated over THIS AUV's own window (owned or not).  Windows of
                               different AUVs are closed at different times (asynchronous updates), so these values are directly
                               comparable across AUVs only when their windows cover the same simulation interval.  Equal ``fresh_steps``
                               alone is insufficient if the windows start at different times
  collect_events               hover steps in which this AUV actually took data (units > 0)
  hover_steps                  hover/service steps of this AUV (data or not)
  visits_started               times this AUV entered r_dc of its target sensor and began hovering
"""
from __future__ import annotations

import numpy as np

KEYS = ("fresh_steps", "fresh_coll_mbit", "fresh_owned_overflow_mbit", "total_overflow_mbit", "collect_events", "hover_steps", "visits_started")


class WindowDiagnostics:
    def __init__(self, n_auv: int):
        self.m = int(n_auv)
        self.a = {k: np.zeros(self.m) for k in KEYS}

    def reset(self) -> None:
        """Zero every counter of every AUV (episode start).  The caller must capture ``partial()`` BEFORE calling this."""
        for v in self.a.values():
            v[:] = 0.0

    def step(self) -> None:
        self.a["fresh_steps"] += 1.0

    def overflow(self, mbit: float, owner: int) -> None:
        self.a["total_overflow_mbit"] += mbit                      # network-level overflow, accumulated separately into EACH AUV's own window
        if owner >= 0:
            self.a["fresh_owned_overflow_mbit"][owner] += mbit

    def collect(self, aid: int, mbit: float, units: float) -> None:
        self.a["hover_steps"][aid] += 1.0
        self.a["fresh_coll_mbit"][aid] += mbit
        if units > 0.0:
            self.a["collect_events"][aid] += 1.0

    def visit(self, aid: int) -> None:
        self.a["visits_started"][aid] += 1.0

    def take(self, i: int) -> dict:
        """Return AUV ``i``'s window counters and start a new window for it (each count belongs to exactly one update)."""
        out = {k: float(v[i]) for k, v in self.a.items()}
        for v in self.a.values():
            v[i] = 0.0
        return out

    def partial(self) -> dict:
        """Per-AUV counters of the still-open window (used to report what an episode reset discards)."""
        return {k: [float(x) for x in v] for k, v in self.a.items()}
