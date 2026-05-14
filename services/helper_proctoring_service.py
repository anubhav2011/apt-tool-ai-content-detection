"""
Small helpers used by `ProctoringService` that don't need class state.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Protocol, Tuple, Any

from app.utils.logger import debug_logger
from app.utils.data_formatting import parse_numeric_value
from app.core.config import ProctoringConfig
from app.client.detection.face_tracking.intel_client import classify_velocity


class _StatusRepoProtocol(Protocol):
    def increment_proctoring_retry(self, interview_id: str) -> None: ...


def _interval_overlap_seconds(a0: float, a1: float, b0: float, b1: float) -> float:
    lo = max(a0, b0)
    hi = min(a1, b1)
    return max(0.0, hi - lo)


def _merge_sorted_intervals(
        ivs: List[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    if not ivs:
        return []
    ivs = sorted((float(a), float(b)) for a, b in ivs if float(b) > float(a) + 1e-9)
    if not ivs:
        return []
    out: List[Tuple[float, float]] = [ivs[0]]
    for a, b in ivs[1:]:
        la, lb = out[-1]
        if a <= lb + 1e-9:
            out[-1] = (la, max(lb, b))
        else:
            out.append((a, b))
    return out


def subtract_span_minus_intervals(
        t0: float,
        t1: float,
        blocks: List[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    """
    Return sub-intervals of [t0, t1] not covered by ``blocks`` (merged internally).
    Used so gaze_* stored spans do not share the same timeline as head_* of the same direction.
    """
    t0, t1 = float(t0), float(t1)
    if t1 <= t0:
        return []
    clipped: List[Tuple[float, float]] = []
    for a, b in blocks:
        a, b = float(a), float(b)
        lo, hi = max(a, t0), min(b, t1)
        if hi > lo + 1e-9:
            clipped.append((lo, hi))
    if not clipped:
        return [(t0, t1)]
    merged = _merge_sorted_intervals(clipped)
    out: List[Tuple[float, float]] = []
    cur = t0
    for a, b in merged:
        if a > cur + 1e-9:
            out.append((cur, a))
        cur = max(cur, b)
    if cur < t1 - 1e-9:
        out.append((cur, t1))
    return [(a, b) for a, b in out if b - a > 1e-6]


def head_events_intervals_by_direction(
        head_events: List[Dict[str, Any]],
        min_duration_sec: float,
) -> Dict[str, List[Tuple[float, float]]]:
    """
    Map head direction (e.g. ``left``) → list of [start, end) intervals from merged
    ``head_*`` rows, only including spans at least ``min_duration_sec`` long.
    """
    by_dir: Dict[str, List[Tuple[float, float]]] = {}
    mn = float(min_duration_sec)
    for e in head_events:
        et = str(e.get("type", ""))
        if not et.startswith("head_"):
            continue
        dur = float(e.get("duration", 0.0) or 0.0)
        if dur + 1e-9 < mn:
            continue
        ex = str(e.get("direction", "") or "").strip()
        d = ex if ex else et.replace("head_", "", 1)
        t0 = float(e.get("timestamp", 0.0))
        t1 = t0 + dur
        by_dir.setdefault(d, []).append((t0, t1))
    return by_dir


def clip_gaze_events_after_subtracting_head_overlap(
        gaze_events: List[Dict[str, Any]],
        head_by_dir: Dict[str, List[Tuple[float, float]]],
) -> List[Dict[str, Any]]:
    """
    Remove timeline segments from each ``gaze_*`` event that overlap head movement
    in the **same** direction (avoids duplicate attribution in logs / DB).
    """
    out: List[Dict[str, Any]] = []
    for ev in gaze_events:
        et = str(ev.get("type", ""))
        if not et.startswith("gaze_"):
            out.append(ev)
            continue
        direction = et.replace("gaze_", "", 1)
        blocks = head_by_dir.get(direction) or []
        t0 = float(ev.get("timestamp", 0.0))
        dur = float(ev.get("duration", 0.0) or 0.0)
        t1 = t0 + dur
        parts = subtract_span_minus_intervals(t0, t1, blocks)
        if not parts:
            continue
        for pa, pb in parts:
            ne = dict(ev)
            ne["timestamp"] = round(pa, 2)
            ne["duration"] = round(pb - pa, 1)
            out.append(ne)
    return sorted(
        out,
        key=lambda x: (float(x.get("timestamp", 0.0)), str(x.get("type", ""))),
    )


def occurrence_start_seconds(value: Any) -> float:
    """Parse gesture occurrence ``timestamp`` (seconds or ``M:SS``) to seconds."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return 0.0
        parts = s.split(":")
        if len(parts) == 2:
            try:
                return max(0.0, int(parts[0]) * 60 + float(parts[1]))
            except (ValueError, TypeError):
                pass
        p = parse_numeric_value(s)
        return max(0.0, float(p)) if p is not None else 0.0
    return 0.0


def head_occurrence_intervals(head_gesture: Optional[Dict]) -> List[Tuple[float, float]]:
    ranges: List[Tuple[float, float]] = []
    if not head_gesture:
        return ranges
    for occ in head_gesture.get("occurrence") or []:
        t0 = occurrence_start_seconds(occ.get("timestamp"))
        dur = float(parse_numeric_value(occ.get("duration")) or 0.0)
        ranges.append((t0, t0 + dur))
    return ranges


def eye_occurrence_overlaps_heads(
        eye_occ: Dict,
        head_ranges: List[Tuple[float, float]],
        min_overlap_seconds: float,
) -> bool:
    t0 = occurrence_start_seconds(eye_occ.get("timestamp"))
    dur = float(parse_numeric_value(eye_occ.get("duration")) or 0.0)
    e0, e1 = t0, t0 + dur
    mn = float(min_overlap_seconds)
    for h0, h1 in head_ranges:
        if _interval_overlap_seconds(e0, e1, h0, h1) >= mn:
            return True
    return False


def _severity_rank(severity: Optional[str]) -> int:
    s = (severity or "").strip().lower()
    return {"low": 1, "medium": 2, "high": 3}.get(s, 0)


def _coalesce_face_missing_severity(a: Optional[str], b: Optional[str]) -> Optional[str]:
    ra, rb = _severity_rank(a), _severity_rank(b)
    inv = {1: "low", 2: "medium", 3: "high"}
    m = max(ra, rb)
    return inv.get(m) if m else (a or b)


def merge_adjacent_violation_events(
        events: List[Dict[str, Any]],
        gap_sec: float,
        *,
        velocity_slow_max: float,
        velocity_moderate_max: float,
) -> List[Dict[str, Any]]:
    """
    Merge consecutive events of the *same* ``type`` when the gap between
    ``prev_end`` and ``next_start`` is ≤ ``gap_sec`` (overlaps merge too).
    Recomputes ``velocity_label`` / ``velocity`` from merged ``velocity_deg_s``.
    Adjacent/overlapping ``face_missing`` rows use conservative ``confidence`` /
    ``avg_detector_confidence`` merges (worst-absence signal wins).
    """
    if not events:
        return []

    def _sort_key(ev: Dict[str, Any]) -> Tuple[float, str]:
        return (float(ev.get("timestamp", 0.0)), str(ev.get("type", "")))

    evs = sorted(events, key=_sort_key)
    out: List[Dict[str, Any]] = []

    def _finalize_velocity(d: Dict[str, Any]) -> None:
        vlab = classify_velocity(
            float(d.get("velocity_deg_s", 0.0) or 0.0),
            slow_max=float(velocity_slow_max),
            moderate_max=float(velocity_moderate_max),
        )
        d["velocity_label"] = vlab
        d["velocity"] = vlab

    cur = dict(evs[0])
    cur_end = float(cur.get("timestamp", 0.0)) + float(
        cur.get("duration", 0.0) or 0.0,
    )
    mf = cur.get("type") == "face_missing"
    mf_sev: Optional[str] = cur.get("face_missing_severity") if mf else None
    mf_frames = int(cur.get("missing_frames", 0) or 0) if mf else 0

    for ev in evs[1:]:
        ts = float(ev.get("timestamp", 0.0))
        dur = float(ev.get("duration", 0.0) or 0.0)
        gap = ts - cur_end
        same = str(ev.get("type")) == str(cur.get("type"))

        if same and gap <= float(gap_sec):
            merge_mf = str(cur.get("type")) == "face_missing"
            new_end = max(cur_end, ts + dur)
            cur_ts_f = float(cur.get("timestamp", 0.0))
            cur["duration"] = round(new_end - cur_ts_f, 1)
            cur["intensity"] = max(
                float(cur.get("intensity", 0.0) or 0.0),
                float(ev.get("intensity", 0.0) or 0.0),
            )
            merge_mf_c = cur.get("type") == "face_missing"
            c1 = float(cur.get("confidence", 0.0) or 0.0)
            c2 = float(ev.get("confidence", 0.0) or 0.0)
            cur["confidence"] = (
                min(c1, c2)
                if merge_mf_c
                else max(c1, c2)
            )
            v1 = float(cur.get("velocity_deg_s", 0.0) or 0.0)
            v2 = float(ev.get("velocity_deg_s", 0.0) or 0.0)
            cur["velocity_deg_s"] = round(max(v1, v2), 3)

            if merge_mf:
                mf_frames += int(ev.get("missing_frames", 0) or 0)
                mf_sev = _coalesce_face_missing_severity(
                    mf_sev,
                    ev.get("face_missing_severity"),
                )
                dcv = max(
                    float(cur.get("detector_conf_velocity", 0.0) or 0.0),
                    float(ev.get("detector_conf_velocity", 0.0) or 0.0),
                )
                cur["missing_frames"] = mf_frames
                cur["face_missing_severity"] = mf_sev
                cur["detector_conf_velocity"] = round(dcv, 3)
                a1 = cur.get("avg_detector_confidence")
                a2 = ev.get("avg_detector_confidence")
                if a1 is not None and a2 is not None:
                    try:
                        cur["avg_detector_confidence"] = round(
                            min(float(a1), float(a2)),
                            3,
                        )
                    except (TypeError, ValueError):
                        pass
            cur_end = new_end
        else:
            _finalize_velocity(cur)
            out.append(cur)
            cur = dict(ev)
            cur_ts = float(cur.get("timestamp", 0.0))
            cur_end = cur_ts + float(cur.get("duration", 0.0) or 0.0)
            mf = cur.get("type") == "face_missing"
            mf_sev = cur.get("face_missing_severity") if mf else None
            mf_frames = int(cur.get("missing_frames", 0) or 0) if mf else 0

    _finalize_velocity(cur)
    out.append(cur)
    return out


def merge_consecutive_eye_movement_events(
        events: List[Dict[str, Any]],
        gap_sec: float,
) -> List[Dict[str, Any]]:
    """
    Merge consecutive gaze-vector eye movement events (type == 'eye_movement') only when:
    - same direction
    - gap between end and next start < gap_sec

    Also deduplicates exact duplicates by (timestamp, duration, direction).
    """
    if not events:
        return []

    def _key(ev: Dict[str, Any]) -> Tuple[float, str]:
        return (float(ev.get("timestamp", 0.0) or 0.0), str(ev.get("direction", "") or ""))

    evs = sorted((dict(e) for e in events), key=_key)

    # Drop exact duplicates that can happen due to timestamp rounding upstream.
    seen = set()
    deduped: List[Dict[str, Any]] = []
    for e in evs:
        ts = round(float(e.get("timestamp", 0.0) or 0.0), 2)
        dur = round(float(e.get("duration", 0.0) or 0.0), 2)
        d = str(e.get("direction", "") or "")
        sig = (ts, dur, d)
        if sig in seen:
            continue
        seen.add(sig)
        e["timestamp"] = ts
        e["duration"] = dur
        deduped.append(e)
    if not deduped:
        return []

    out: List[Dict[str, Any]] = []
    cur = dict(deduped[0])
    cur_dir = str(cur.get("direction", "") or "")
    cur_ts = float(cur.get("timestamp", 0.0) or 0.0)
    cur_end = cur_ts + float(cur.get("duration", 0.0) or 0.0)

    for ev in deduped[1:]:
        ts = float(ev.get("timestamp", 0.0) or 0.0)
        dur = float(ev.get("duration", 0.0) or 0.0)
        end = ts + dur
        d = str(ev.get("direction", "") or "")
        gap = ts - cur_end

        if d == cur_dir and gap <= float(gap_sec) + 1e-9:
            # Merge spans
            new_end = max(cur_end, end)
            cur["duration"] = round(new_end - cur_ts, 2)
            cur["intensity"] = max(
                float(cur.get("intensity", 0.0) or 0.0),
                float(ev.get("intensity", 0.0) or 0.0),
            )
            # Confidence as duration-weighted average
            c1 = float(cur.get("confidence", 0.0) or 0.0)
            c2 = float(ev.get("confidence", 0.0) or 0.0)
            d1 = max(1e-6, float(cur_end - cur_ts))
            d2 = max(1e-6, float(dur))
            cur["confidence"] = round((c1 * d1 + c2 * d2) / (d1 + d2), 3)

            cur_end = new_end

            # Recompute velocity label from merged max intensity
            mi = float(cur.get("intensity", 0.0) or 0.0)
            if mi < 15:
                v = "slow"
            elif mi < 25:
                v = "moderate"
            else:
                v = "rapid"
            cur["velocity"] = v
            cur["velocity_label"] = v
            continue

        out.append(cur)
        cur = dict(ev)
        cur_dir = str(cur.get("direction", "") or "")
        cur_ts = float(cur.get("timestamp", 0.0) or 0.0)
        cur_end = cur_ts + float(cur.get("duration", 0.0) or 0.0)

    out.append(cur)
    return out


def merge_nearby_gesture_occurrences(
        occurrences: List[Dict[str, Any]],
        *,
        merge_window_sec: float,
        require_same_direction: bool = True,
) -> List[Dict[str, Any]]:
    """
    Merge gesture occurrences that are effectively duplicates due to rounding / slicing.

    Rules (used for DB duplicate prevention & post-merge cleanup):
    - Sort by start timestamp
    - Merge if same direction (optional) AND next_start - prev_start < merge_window_sec
      OR if next_start <= prev_end (overlap)
    - Timestamp kept as earliest start; duration extends to cover both
    - Intensity becomes max, confidence becomes max, velocity becomes max (if numeric)
    """
    if not occurrences:
        return []

    win = float(merge_window_sec)
    evs = sorted((dict(o) for o in occurrences), key=lambda x: occurrence_start_seconds(x.get("timestamp")))
    out: List[Dict[str, Any]] = []

    def _dir(o: Dict[str, Any]) -> str:
        d = o.get("direction")
        return str(d) if isinstance(d, str) else ""

    cur = dict(evs[0])
    cur_start = occurrence_start_seconds(cur.get("timestamp"))
    cur_dur = float(parse_numeric_value(cur.get("duration")) or 0.0)
    cur_end = cur_start + max(0.0, cur_dur)
    cur_dir = _dir(cur)

    for nxt in evs[1:]:
        ns = occurrence_start_seconds(nxt.get("timestamp"))
        nd = _dir(nxt)
        ndur = float(parse_numeric_value(nxt.get("duration")) or 0.0)
        ne = ns + max(0.0, ndur)

        same_dir = (not require_same_direction) or (cur_dir and nd and cur_dir == nd) or (not cur_dir and not nd)
        overlaps = ns <= cur_end + 1e-9
        gap_from_end = ns - cur_end  # positive => real gap, negative => overlap
        near = gap_from_end <= win + 1e-9

        if same_dir and (overlaps or near):
            # Extend window
            new_end = max(cur_end, ne)
            cur["duration"] = round(new_end - cur_start, 2)

            # Intensity: keep max numeric
            ci = parse_numeric_value(cur.get("intensity"))
            ni = parse_numeric_value(nxt.get("intensity"))
            if ci is not None or ni is not None:
                cur["intensity"] = round(max(float(ci or 0.0), float(ni or 0.0)), 2)

            # Confidence: keep max numeric
            cc = parse_numeric_value(cur.get("confidence"))
            nc = parse_numeric_value(nxt.get("confidence"))
            if cc is not None or nc is not None:
                cur["confidence"] = round(max(float(cc or 0.0), float(nc or 0.0)), 3)

            # Velocity: keep max numeric if available; else preserve existing
            cv = parse_numeric_value(cur.get("velocity"))
            nv = parse_numeric_value(nxt.get("velocity"))
            if cv is not None or nv is not None:
                cur["velocity"] = round(max(float(cv or 0.0), float(nv or 0.0)), 2)

            cur_end = new_end
            continue

        out.append(cur)
        cur = dict(nxt)
        cur_start = ns
        cur_dur = float(parse_numeric_value(cur.get("duration")) or 0.0)
        cur_end = cur_start + max(0.0, cur_dur)
        cur_dir = _dir(cur)

    out.append(cur)
    return out


def split_face_missing_by_max_duration(
        events: List[Dict[str, Any]],
        max_sec: float,
) -> List[Dict[str, Any]]:
    if max_sec <= 0.0 or not events:
        return events
    out: List[Dict[str, Any]] = []
    for e in events:
        if str(e.get("type", "")) != "face_missing":
            out.append(e)
            continue
        dur = float(e.get("duration", 0.0) or 0.0)
        if dur <= max_sec + 1e-9:
            out.append(e)
            continue
        ts0 = float(e.get("timestamp", 0.0))
        end = ts0 + dur
        t = ts0
        while end - t >= max_sec - 1e-9:
            ne = dict(e)
            ne["timestamp"] = round(t, 2)
            ne["duration"] = round(max_sec, 1)
            out.append(ne)
            t += max_sec
        if end - t > 1e-6:
            ne = dict(e)
            ne["timestamp"] = round(t, 2)
            ne["duration"] = round(end - t, 1)
            out.append(ne)
    return sorted(out, key=lambda x: (float(x.get("timestamp", 0.0)), str(x.get("type", ""))))


def split_head_events_by_max_duration(
        events: List[Dict[str, Any]],
        max_sec: float,
) -> List[Dict[str, Any]]:
    """
    After merge, long ``head_*`` rows are split so stored segments stay ≤ ``max_sec``.
    (Merge can otherwise glue capped raw segments back into one long interval.)
    """
    if max_sec <= 0.0 or not events:
        return events
    out: List[Dict[str, Any]] = []
    for e in events:
        et = str(e.get("type", ""))
        if not et.startswith("head_"):
            out.append(e)
            continue
        dur = float(e.get("duration", 0.0) or 0.0)
        if dur <= max_sec + 1e-9:
            out.append(e)
            continue
        ts0 = float(e.get("timestamp", 0.0))
        end = ts0 + dur
        t = ts0
        while end - t >= max_sec - 1e-9:
            ne = dict(e)
            ne["timestamp"] = round(t, 2)
            ne["duration"] = round(max_sec, 1)
            out.append(ne)
            t += max_sec
        if end - t > 1e-6:
            ne = dict(e)
            ne["timestamp"] = round(t, 2)
            ne["duration"] = round(end - t, 1)
            out.append(ne)
    return sorted(out, key=lambda x: (float(x.get("timestamp", 0.0)), str(x.get("type", ""))))


def bump_risk_tier(level: Optional[str]) -> Optional[str]:
    if level == "normal":
        return "suspicious"
    if level == "suspicious":
        return "high_risk"
    return level


def record_proctoring_failure(
    status_repository: _StatusRepoProtocol,
    interview_id: str,
) -> None:
    try:
        status_repository.increment_proctoring_retry(interview_id)
    except Exception as exc:
        debug_logger.error(
            f"Failed to increment proctoring_retry_count for "
            f"interview {interview_id}: {exc}",
            exc_info=True,
        )


class EventRiskClassifier:
    """
    Risk bands apply to *merged* spans (detect fast → merge → classify → store).

    Head + eye (after ``POST_MERGE_STORE_MIN_HEAD_EYE_SEC`` gate at report time):
      < store_min → ignore (not persisted)
      < ``HEAD_EYE_RISK_SUSPICIOUS_MIN_SEC`` → normal
      < ``HEAD_EYE_RISK_HIGH_MIN_SEC`` → suspicious
      else → high_risk
      Spans shorter than ``HEAD_EYE_MAX_HIGH_RISK_DURATION_SEC`` are never ``high_risk``
      (velocity / eye–head bumps are capped at suspicious).

    Face missing: duration + mean detector confidence + local frequency in
    ``FACE_MISSING_FREQUENCY_WINDOW_SEC`` (see ``classify_face_missing``). Multi-face → high_risk.

    Velocity / eye–head overlap: one-tier bump only when duration ≥
    ``HEAD_EYE_VELOCITY_OVERLAP_BUMP_MIN_SEC`` so short glances are not escalated.
    """

    def __init__(self, config: ProctoringConfig) -> None:
        self._config = config

    def _head_eye_store_min(self) -> float:
        return float(getattr(self._config, "POST_MERGE_STORE_MIN_HEAD_EYE_SEC", 1.2))

    def _bump_floor_sec(self) -> float:
        return float(
            getattr(self._config, "HEAD_EYE_VELOCITY_OVERLAP_BUMP_MIN_SEC", 1.5),
        )

    def classify_multiple_faces(self) -> str:
        return "high_risk"

    def classify(
        self,
        gesture_name: str,
        direction: Optional[str],
        duration_seconds: float,
        velocity_label: str = "slow",
        is_compound: bool = False,
        overlaps_head_event: bool = False,
    ) -> Optional[str]:
        _ = is_compound  # retained for call-site compatibility; overlap covers compound signal
        direction_s = (direction or "").strip().lower()
        if not direction_s:
            return None

        vel = (velocity_label or "").strip().lower()
        velocity_boost = vel == "rapid"
        dur = float(duration_seconds or 0.0)
        short_hi_cap = float(
            getattr(self._config, "HEAD_EYE_MAX_HIGH_RISK_DURATION_SEC", 2.0),
        )

        if gesture_name == "head_movement":
            result = self._tier_head_eye(dur)
        elif gesture_name == "eye_movement":
            result = self._tier_head_eye(dur)
        else:
            return None

        bump_floor = self._bump_floor_sec()
        if (
            velocity_boost
            and dur >= bump_floor
            and result not in (None, "ignore")
        ):
            if dur >= short_hi_cap:
                if result != "high_risk":
                    result = bump_risk_tier(result)
            elif result == "normal":
                result = "suspicious"

        if (
            overlaps_head_event
            and gesture_name == "eye_movement"
            and dur >= bump_floor
            and result not in (None, "ignore")
        ):
            if dur >= short_hi_cap:
                if result != "high_risk":
                    result = bump_risk_tier(result)
            elif result == "normal":
                result = "suspicious"

        if dur + 1e-9 < short_hi_cap and result == "high_risk":
            result = "suspicious"

        return result

    def classify_face_missing(
        self,
        duration_seconds: float,
        *,
        absence_severity: Optional[str] = None,
        avg_detector_confidence: Optional[float] = None,
        peer_count_in_frequency_window: int = 1,
        velocity_label: str = "slow",
    ) -> str:
        _ = absence_severity  # retained for callers that still send tracker severity hints
        d = float(duration_seconds or 0.0)
        ign = float(getattr(self._config, "FACE_MISSING_CLASSIFY_IGNORE_SEC", 2.0))
        n_mx = float(
            getattr(self._config, "FACE_MISSING_CLASSIFY_NORMAL_MAX_SEC", 5.0),
        )
        s_mx = float(
            getattr(self._config, "FACE_MISSING_CLASSIFY_SUSPICIOUS_MAX_SEC", 15.0),
        )
        if d + 1e-9 < ign:
            return "ignore"

        if d <= n_mx:
            tier: Optional[str] = "normal"
        elif d <= s_mx:
            tier = "suspicious"
        else:
            tier = "high_risk"

        adc = avg_detector_confidence
        ceil_avg = float(
            getattr(self._config, "FACE_MISSING_AVG_CONF_DOWNGRADE_CEILING", 0.20),
        )
        vel = str(velocity_label or "slow").strip().lower()
        freq_min = int(
            getattr(self._config, "FACE_MISSING_FREQUENCY_BOOST_MIN_EVENTS", 3),
        )
        fc = max(1, int(peer_count_in_frequency_window))

        if adc is not None and float(adc) + 1e-9 < ceil_avg:
            if tier == "high_risk":
                tier = "suspicious"
            elif tier == "suspicious":
                tier = "normal"

        if fc >= freq_min and tier in ("normal", "suspicious"):
            tier = bump_risk_tier(tier)

        if tier == "high_risk" and (vel == "rapid" or (adc is not None and float(adc) + 1e-9 < ceil_avg)):
            tier = "suspicious"
        if tier == "high_risk" and fc >= freq_min + 2:
            tier = "suspicious"

        return tier if tier else "ignore"

    def _tier_head_eye(self, dur: float) -> Optional[str]:
        store_min = self._head_eye_store_min()
        if dur < store_min:
            return "ignore"
        sus = float(getattr(self._config, "HEAD_EYE_RISK_SUSPICIOUS_MIN_SEC", 2.5))
        hi = float(getattr(self._config, "HEAD_EYE_RISK_HIGH_MIN_SEC", 5.0))
        if dur < sus:
            return "normal"
        if dur <= hi:
            return "suspicious"
        return "high_risk"

