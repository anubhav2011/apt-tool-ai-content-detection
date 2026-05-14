import os

# Must be set before importing cv2 (affects FFmpeg backend).
os.environ.setdefault(
    "OPENCV_FFMPEG_READ_ATTEMPTS",
    os.getenv("OPENCV_FFMPEG_READ_ATTEMPTS") or "20000",
)

import cv2
import numpy as np
import tempfile
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple, Any

import requests
from app.utils.logger import debug_logger, is_proctoring_diagnostics_enabled
from app.utils.data_formatting import parse_numeric_value, seconds_to_mmss

from app.services.helper_proctoring_service import (
    EventRiskClassifier,
    clip_gaze_events_after_subtracting_head_overlap,
    eye_occurrence_overlaps_heads,
    head_events_intervals_by_direction,
    merge_consecutive_eye_movement_events,
    merge_adjacent_violation_events,
    split_face_missing_by_max_duration,
    split_head_events_by_max_duration,
)
from app.core.config import IntelDetectionConfig, ProctoringConfig
from app.core.exceptions import VideoDownloadError, VideoProcessingError
from .base_proctoring_processing_service import IVideoProcessingService
from .detection_service import DetectionService
from .object_detection_service import ObjectDetectionSession

_SENTINEL   = object()


class _AnalyzerError:
    __slots__ = ("exc",)
    def __init__(self, exc: Exception) -> None:
        self.exc = exc


class VideoProcessingService(IVideoProcessingService):
    # Orchestrates frame extraction, analysis, and reporting.

    def __init__(self, config: ProctoringConfig) -> None:
        self.config = config
        self._setup()

    def _setup(self) -> None:
        self.detection_service = DetectionService(self.config)
        self._object_session = ObjectDetectionSession(self.config)
        self.detection_service.violation_tracker._last_active_yaw_time = -999.0
        debug_logger.info("VideoProcessingService initialised")

    def _resize_frame(self, frame: np.ndarray) -> np.ndarray:
        if frame is None or frame.size == 0:
            return frame

        h, w = frame.shape[:2]
        if h == 0 or w == 0:
            return frame

        max_dim = max(h, w)
        if max_dim > self.config.MAX_FRAME_DIMENSION:
            scale = self.config.MAX_FRAME_DIMENSION / max_dim
            frame = cv2.resize(
                frame,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_LINEAR,
            )
        return frame

    def _validate_frame(self, frame: np.ndarray) -> bool:
        if frame is None or frame.size == 0:
            return False
        if frame.shape[0] < 4 or frame.shape[1] < 4:
            return False
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean = float(np.mean(gray))
        std  = float(np.std(gray))
        min_mean = float(self.config.FRAME_VALIDATION_MIN_MEAN_GRAY)
        min_std = float(self.config.FRAME_VALIDATION_MIN_STD_GRAY)
        if mean < min_mean or std < min_std:
            return False
        return True

    def _initialize_intel_models(self) -> bool:
        if str(self.config.DETECTION_CLIENT).lower() != "intel":
            return True
        client = self.detection_service._detection_client
        if not getattr(client, "_available", False):
            debug_logger.warning(
                "Intel detection client models not available. "
                "Check DETECTION_CLIENT=intel and model XML/bin paths.",
            )
            return False
        mandatory = (
            "_face_detector",
            "_landmarks_detector",
            "_head_pose_estimator",
            "_gaze_estimator",
        )
        for attr in mandatory:
            if not hasattr(client, attr):
                debug_logger.error("[APT] Missing Intel subsystem: %s", attr)
                return False
        debug_logger.info("[APT] Intel OpenVINO models initialized and ready")
        return True

    def _process_frame_with_intel(
        self,
        frame: np.ndarray,
        timestamp: float,
        frame_index: int,
        thresholds: Dict[str, float],
        apply_violation_update: bool,
    ) -> Optional[Dict]:
        # `apply_violation_update` is False during warmup to avoid skewing early events.
        try:
            result = self.detection_service.detect_frame(frame, float(timestamp))
            if apply_violation_update:
                self.detection_service.update_violations_from_result(
                    float(timestamp),
                    result,
                    thresholds,
                )
            return result
        except Exception as e:
            debug_logger.warning(
                "Frame %s Intel detection/update failed: %s",
                frame_index,
                e,
                exc_info=True,
            )
            return None

    def _timestamp_after_read(
        self,
        cap: cv2.VideoCapture,
        frame_index: int,
        fps_fallback: float,
    ) -> float:
        # Timestamp is derived either from fps+frame_index or CAP_PROP_POS_MSEC (env-configurable).
        mode = (os.getenv("PROCTORING_VIDEO_TIMESTAMP_MODE") or "fps").strip().lower()
        if mode in ("fps", "frame", "frame_index", "index"):
            cand = (
                float(frame_index) / float(fps_fallback)
                if fps_fallback > 0
                else float(frame_index)
            )
        else:
            try:
                msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            except (TypeError, ValueError):
                msec = 0.0
            if msec > 0:
                cand = msec / 1000.0
            elif fps_fallback > 0:
                cand = float(frame_index) / float(fps_fallback)
            else:
                cand = float(frame_index)

        prev = getattr(self, "_last_frame_timestamp_sec", None)
        if prev is not None and cand < prev:
            cand = prev
        self._last_frame_timestamp_sec = cand
        return cand

    def _run_parallel_pipeline(
        self,
        cap:        cv2.VideoCapture,
        fps:        float,
        frame_skip: int,
        thresholds: Dict[str, float],
        warmup:     float,
    ) -> Tuple[int, float]:
        # 3-thread producer→analyzer→aggregator pipeline (reader order may be buffered/reordered).
        frame_queue:   queue.Queue = queue.Queue(maxsize=60)
        results_queue: queue.Queue = queue.Queue(maxsize=60)
        frames_processed   = [0]
        last_timestamp     = [0.0]
        pipeline_error     = [None]

        def reader() -> None:
            frame_idx = 0
            try:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    current_time = self._timestamp_after_read(cap, frame_idx, fps)
                    if frame_idx % frame_skip != 0:
                        frame_idx += 1
                        continue
                    frame        = self._resize_frame(frame)
                    if not self._validate_frame(frame):
                        frame_idx += 1
                        continue
                    frame_queue.put((frame_idx, current_time, frame))
                    frame_idx += 1
            except Exception as e:
                debug_logger.exception("reader thread error: %s", e)
            finally:
                frame_queue.put(_SENTINEL)

        def analyzer() -> None:
            while True:
                try:
                    item = frame_queue.get(timeout=1.0)
                except queue.Empty:
                    continue
                if item is _SENTINEL:
                    results_queue.put(_SENTINEL)
                    return
                frame_idx, current_time, frame = item
                fr = self.detection_service.detect_frame(frame, current_time)
                results_queue.put((frame_idx, {
                    "timestamp": current_time,
                    **fr,
                }))

        def aggregator() -> None:
            REORDER_WINDOW    = 32    # frames to buffer before force-flush
            MAX_BUFFER_SIZE   = 512   # hard cap to prevent memory leak
            reorder_buffer: List[Tuple[int, Dict]] = []
            count = 0

            def _flush_buffer(force: bool = False) -> None:
                nonlocal count
                if not reorder_buffer:
                    return
                reorder_buffer.sort(key=lambda x: x[0])
                flush_count = len(reorder_buffer) if force else max(
                    0, len(reorder_buffer) - REORDER_WINDOW // 2
                )
                to_flush = reorder_buffer[:flush_count]
                del reorder_buffer[:flush_count]
                for _, r in to_flush:
                    ts = r["timestamp"]
                    if ts >= warmup:
                        try:
                            fr = {k: v for k, v in r.items() if k != "timestamp"}
                            self.detection_service.update_violations_from_result(
                                ts, fr, thresholds,
                            )
                        except Exception as upd_exc:
                            debug_logger.debug(
                                f"update_violations_from_result error at ts={ts:.2f}: {upd_exc}"
                            )
                    if ts > last_timestamp[0]:
                        last_timestamp[0] = ts
                    count += 1

            try:
                while True:
                    try:
                        item = results_queue.get(timeout=1.0)
                    except queue.Empty:
                        if reorder_buffer:
                            _flush_buffer(force=False)
                        continue

                    if isinstance(item, _AnalyzerError):
                        pipeline_error[0] = item.exc
                        _flush_buffer(force=True)
                        break

                    if item is _SENTINEL:
                        _flush_buffer(force=True)
                        break

                    frame_idx, result = item
                    reorder_buffer.append((frame_idx, result))

                    if len(reorder_buffer) >= MAX_BUFFER_SIZE:
                        debug_logger.warning(
                            f"Parallel pipeline: reorder buffer reached "
                            f"{MAX_BUFFER_SIZE} — force-flushing to prevent "
                            f"memory leak (possible frame index gap)"
                        )
                        _flush_buffer(force=True)
                    elif len(reorder_buffer) >= REORDER_WINDOW:
                        _flush_buffer(force=False)

            except Exception as e:
                debug_logger.exception("aggregator thread error: %s", e)
                pipeline_error[0] = e

            frames_processed[0] = count

        t_reader     = threading.Thread(target=reader,     daemon=True)
        t_analyzer   = threading.Thread(target=analyzer,   daemon=True)
        t_aggregator = threading.Thread(target=aggregator, daemon=True)

        t_reader.start()
        t_analyzer.start()
        t_aggregator.start()

        t_reader.join()
        t_analyzer.join()
        t_aggregator.join()

        if pipeline_error[0] is not None:
            raise VideoProcessingError(
                f"Parallel pipeline failed: {pipeline_error[0]}", 5013
            )

        return frames_processed[0], last_timestamp[0]

    def _download_video(self, video_url: str) -> str:
        tmp       = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        temp_path = tmp.name
        tmp.close()
        try:
            debug_logger.debug(f"Downloading video: {video_url}")
            resp = requests.get(video_url, stream=True, timeout=60)
            resp.raise_for_status()
            with open(temp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
            debug_logger.debug(f"Download complete → {temp_path}")
            return temp_path
        except Exception as e:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            raise VideoDownloadError(
                f"Failed to download video: {e}", 5010
            )

    def process_video(self, video_path: str, session_id: str) -> Dict:
        start_time        = time.time()
        downloaded_file   = None
        video_path_to_use = video_path
        cap = None

        try:
            diag  = is_proctoring_diagnostics_enabled()
            vpath = (video_path or "").strip()
            if vpath.startswith(("http://", "https://")):
                downloaded_file   = self._download_video(video_path)
                video_path_to_use = downloaded_file

            cap = cv2.VideoCapture(video_path_to_use)
            if not cap.isOpened():
                raise VideoProcessingError(
                    f"Cannot open video: {video_path_to_use}", 5011
                )

            self._last_frame_timestamp_sec = None

            if not self._initialize_intel_models():
                raise VideoProcessingError(
                    "Intel OpenVINO detection models failed to initialise. "
                    "Install OMZ/IR weights or set INTEL_*_MODEL_XML paths.",
                    5014,
                )

            fps_raw = cap.get(cv2.CAP_PROP_FPS)
            fps     = float(fps_raw) if fps_raw and fps_raw > 0 else float(
                self.config.TARGET_FPS
            )

            total_frames   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap_duration   = (
                total_frames / fps if fps > 0 and total_frames > 0 else 0.0
            )

            if diag:
                debug_logger.debug(
                    f"Video → FPS:{fps:.1f} | Frames:{total_frames} "
                    f"| Duration:{cap_duration:.1f}s"
                )

            frame_skip = max(1, int(round(fps / max(self.config.TARGET_FPS, 1))))
            dc = self.config.get_detection_config()
            if isinstance(dc, IntelDetectionConfig):
                mult = max(1, int(dc.INTEL_FRAME_SKIP_INTERVAL))
                if mult > 1:
                    frame_skip = max(1, frame_skip * mult)
            if diag:
                debug_logger.debug(
                    f"Sampling every {frame_skip} frame(s) "
                    f"≈ {self.config.TARGET_FPS} FPS target"
                )

            thresholds = self.config.get_default_thresholds()
            if diag:
                debug_logger.debug(
                    f"Thresholds → "
                    f"eye_h={thresholds['eye_horizontal']}° "
                    f"eye_v={thresholds['eye_vertical']}° "
                    f"yaw={thresholds['yaw']}° "
                    f"pitch={thresholds['pitch']}°"
                )

            warmup           = float(self.config.WARMUP_SECONDS)
            frame_idx        = 0
            frames_processed = 0
            last_timestamp   = 0.0
            last_timestamp_raw = 0.0
            yolo_stride = max(1, int(self.config.YOLO_FRAME_STRIDE))

            if self.config.ENABLE_PARALLEL_PROCESSING:
                if diag:
                    debug_logger.debug("Using parallel 3-thread pipeline")
                frames_processed, last_timestamp = self._run_parallel_pipeline(
                    cap, fps, frame_skip, thresholds, warmup
                )
                last_timestamp_raw = last_timestamp

            else:
                yolo_on = (
                    self._object_session is not None
                    and self._object_session.enabled
                )
                mp_yolo_pool = (
                    ThreadPoolExecutor(max_workers=2, thread_name_prefix="vp_seq_yolo")
                    if yolo_on
                    else None
                )
                try:
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break

                        current_time = self._timestamp_after_read(cap, frame_idx, fps)

                        if frame_idx % frame_skip != 0:
                            frame_idx += 1
                            continue

                        frame = self._resize_frame(frame)

                        if not self._validate_frame(frame):
                            debug_logger.debug(
                                f"[{current_time:.1f}s] Frame {frame_idx} "
                                f"rejected (corrupt/black)"
                            )
                            frame_idx += 1
                            continue

                        if yolo_on and frame_idx % yolo_stride == 0:
                            try:
                                self._object_session.process_frame(frame, current_time)
                            except Exception as yolo_err:
                                debug_logger.debug(
                                    f"YOLO process_frame skipped at {current_time:.2f}s: "
                                    f"{yolo_err}"
                                )

                        use_intel = (
                            str(self.config.DETECTION_CLIENT).lower() == "intel"
                        )
                        if use_intel:
                            frame_result = self._process_frame_with_intel(
                                frame,
                                current_time,
                                frame_idx,
                                thresholds,
                                apply_violation_update=(current_time >= warmup),
                            )
                            if frame_result is None:
                                frame_idx += 1
                                continue
                        else:
                            frame_result = self.detection_service.detect_frame(
                                frame, current_time,
                            )

                        if diag and frames_processed % 60 == 0:
                            debug_logger.debug(
                                f"[{current_time:.1f}s] "
                                f"gaze=({frame_result['gaze_h']},{frame_result['gaze_v']}) "
                                f"head=({frame_result['yaw']},{frame_result['pitch']}) "
                                f"faces={frame_result['num_faces']} "
                                f"g_conf={frame_result['gaze_confidence']:.2f} "
                                f"h_conf={frame_result['head_confidence']:.2f} "
                                f"occ={frame_result['occlusion_ratio']:.2f}"
                            )

                        if current_time >= warmup:
                            if not use_intel:
                                self.detection_service.update_violations_from_result(
                                    current_time,
                                    frame_result,
                                    thresholds,
                                )

                            last_timestamp    = current_time
                            last_timestamp_raw = current_time
                            frames_processed += 1

                        frame_idx += 1
                finally:
                    if mp_yolo_pool is not None:
                        mp_yolo_pool.shutdown(wait=True)

            cap.release()

            video_duration = max(cap_duration, last_timestamp_raw)
            if video_duration <= 0.0 and last_timestamp > 0.0:
                video_duration = last_timestamp
            if diag and abs(cap_duration - last_timestamp_raw) > 2.0:
                debug_logger.debug(
                    f"Duration mismatch: cap_reported={cap_duration:.1f}s "
                    f"last_frame={last_timestamp_raw:.1f}s "
                    f"using={video_duration:.1f}s"
                )

            self.detection_service.violation_tracker.finalize(
                timeline_end_sec=(
                    float(last_timestamp_raw)
                    if float(last_timestamp_raw or 0.0) > 0.0
                    else None
                ),
            )

            object_gestures: List[Dict[str, Any]] = []
            if (
                self._object_session is not None
                and self._object_session.enabled
            ):
                self._object_session.finalize(float(last_timestamp))
                object_gestures = self._object_session.to_gesture_dicts()

            processing_time = time.time() - start_time
            fps_source = fps
            fps_sampled = (
                frames_processed / video_duration if video_duration > 0 else 0.0
            )

            report = self._generate_report(
                session_id,
                thresholds,
                processing_time,
                video_duration,
                frames_processed,
                fps_source,
                fps_sampled,
                object_gestures,
            )

            debug_logger.debug(
                f"Done in {processing_time:.2f}s — "
                f"{len(report['analysis']['gestures'])} gesture types | "
                f"{frames_processed} frames processed"
            )
            return report

        except (VideoDownloadError, VideoProcessingError):
            raise
        except Exception as e:
            debug_logger.exception("Error processing video: %s", e)
            raise VideoProcessingError(
                f"Video processing failed: {e}", 5012
            )
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            if downloaded_file and os.path.exists(downloaded_file):
                try:
                    os.unlink(downloaded_file)
                except Exception as cleanup_err:
                    debug_logger.warning(
                        f"Failed to delete temp file: {cleanup_err}"
                    )

    def _generate_report(
        self,
        session_id:       str,
        thresholds:       Dict,
        processing_time:  float,
        video_duration:   float,
        frames_processed: int,
        fps_source:       float,
        fps_sampled:      float,
        object_gestures:  Optional[List[Dict[str, Any]]] = None,
    ) -> Dict:
        diag = is_proctoring_diagnostics_enabled()
        events = self.detection_service.get_violation_events()
        try:
            self.detection_service.eye_movement_detector.finalize()
            events.extend(self.detection_service.eye_movement_detector.events)
        except Exception:
            pass
        if diag:
            debug_logger.debug(f"Total violation events: {len(events)}")

        tally: Dict[str, int] = {}
        for ev in events:
            tally[ev["type"]] = tally.get(ev["type"], 0) + 1
        if diag:
            debug_logger.debug(f"Event breakdown: {tally}")

        gap = float(getattr(self.config, "EVENT_MERGE_MAX_GAP_SEC", 0.5))
        det_cfg = self.config.get_detection_config()
        v_slow = float(det_cfg.VELOCITY_SLOW_MAX)
        v_mod = float(det_cfg.VELOCITY_MODERATE_MAX)
        store_head_eye = float(
            getattr(self.config, "POST_MERGE_STORE_MIN_HEAD_EYE_SEC", 0.8),
        )

        head_events = merge_adjacent_violation_events(
            [e for e in events if str(e.get("type", "")).startswith("head_")],
            gap,
            velocity_slow_max=v_slow,
            velocity_moderate_max=v_mod,
        )
        head_cap = float(
            getattr(self.config, "HEAD_MOVEMENT_MAX_SEGMENT_SEC", 0.0) or 0.0,
        )
        if head_cap > 0:
            head_events = split_head_events_by_max_duration(head_events, head_cap)
        eye_events = merge_adjacent_violation_events(
            [e for e in events if str(e.get("type", "")).startswith("gaze_")],
            gap,
            velocity_slow_max=v_slow,
            velocity_moderate_max=v_mod,
        )
        head_ivdirs = head_events_intervals_by_direction(head_events, 0.0)
        eye_events = clip_gaze_events_after_subtracting_head_overlap(
            eye_events, head_ivdirs,
        )
        eye_events = merge_adjacent_violation_events(
            eye_events,
            gap,
            velocity_slow_max=v_slow,
            velocity_moderate_max=v_mod,
        )
        face_missing_events = merge_adjacent_violation_events(
            [e for e in events if e.get("type") == "face_missing"],
            gap,
            velocity_slow_max=v_slow,
            velocity_moderate_max=v_mod,
        )
        fm_cap = float(
            getattr(self.config, "FACE_MISSING_MERGED_MAX_SEGMENT_SEC", 15.0) or 15.0,
        )
        if fm_cap > 0.0:
            face_missing_events = split_face_missing_by_max_duration(
                face_missing_events,
                fm_cap,
            )
        micro_drop = float(
            getattr(self.config, "FACE_MISSING_MICRO_FRAGMENT_DROP_SEC", 1.5) or 0.0,
        )
        if micro_drop > 0.0:
            face_missing_events = [
                e for e in face_missing_events
                if float(e.get("duration", 0.0) or 0.0) + 1e-9 >= micro_drop
            ]
        multi_face_events = merge_adjacent_violation_events(
            [e for e in events if e.get("type") == "multiple_faces"],
            gap,
            velocity_slow_max=v_slow,
            velocity_moderate_max=v_mod,
        )

        clf = EventRiskClassifier(self.config)
        hyb_ov = float(self.config.HYBRID_EYE_HEAD_MIN_OVERLAP_SEC)
        store_face_miss = float(
            getattr(self.config, "FACE_MISSING_STORE_MIN_SEC", 1.0),
        )

        head_ivs = [
            (float(e["timestamp"]), float(e["timestamp"]) + float(e["duration"]))
            for e in head_events
            if float(e.get("duration", 0.0) or 0.0) >= store_head_eye
        ]

        def _axis_dir(ev: Dict[str, Any], prefix: str) -> str:
            explicit = str(ev.get("direction", "") or "").strip()
            if explicit:
                return explicit
            return str(ev.get("type", "")).replace(prefix, "", 1)

        merged_head_kept: List[Dict[str, Any]] = []
        for e in head_events:
            dur = float(e.get("duration", 0.0) or 0.0)
            if dur < store_head_eye:
                continue
            risk = clf.classify(
                "head_movement",
                _axis_dir(e, "head_"),
                dur,
                velocity_label=str(e.get("velocity_label") or e.get("velocity") or "slow"),
            )
            if risk in (None, "ignore"):
                continue
            row = dict(e)
            row["event_risk"] = risk
            merged_head_kept.append(row)

        merged_eye_kept: List[Dict[str, Any]] = []
        for e in eye_events:
            dur = float(e.get("duration", 0.0) or 0.0)
            if dur < store_head_eye:
                continue
            overlaps = False
            if head_ivs:
                overlaps = eye_occurrence_overlaps_heads(
                    {
                        "timestamp": float(e.get("timestamp", 0.0)),
                        "duration": dur,
                    },
                    head_ivs,
                    hyb_ov,
                )
            risk = clf.classify(
                "eye_movement",
                _axis_dir(e, "gaze_"),
                dur,
                velocity_label=str(e.get("velocity_label") or e.get("velocity") or "slow"),
                overlaps_head_event=overlaps,
            )
            if risk in (None, "ignore"):
                continue
            row = dict(e)
            row["event_risk"] = risk
            merged_eye_kept.append(row)

        merged_fm_kept: List[Dict[str, Any]] = []
        fm_for_risk = sorted(
            face_missing_events,
            key=lambda x: float(x.get("timestamp", 0.0) or 0.0),
        )
        freq_win = float(
            getattr(self.config, "FACE_MISSING_FREQUENCY_WINDOW_SEC", 20.0),
        )
        for e in fm_for_risk:
            dur = float(e.get("duration", 0.0) or 0.0)
            if dur < store_face_miss:
                continue
            t0 = float(e.get("timestamp", 0.0) or 0.0)
            lo = t0 - freq_win
            peer_n = sum(
                1 for x in fm_for_risk
                if lo - 1e-9 <= float(x.get("timestamp", 0.0) or 0.0) <= t0 + 1e-9
            )
            adc_raw = e.get("avg_detector_confidence")
            adc_p = (
                float(parse_numeric_value(adc_raw))
                if adc_raw is not None
                else None
            )
            risk = clf.classify_face_missing(
                dur,
                absence_severity=e.get("face_missing_severity"),
                avg_detector_confidence=adc_p,
                peer_count_in_frequency_window=peer_n,
                velocity_label=str(
                    e.get("velocity_label") or e.get("velocity") or "slow",
                ),
            )
            if risk == "ignore":
                continue
            row = dict(e)
            row["event_risk"] = risk
            merged_fm_kept.append(row)

        merged_mf_kept: List[Dict[str, Any]] = []
        for e in multi_face_events:
            row = dict(e)
            row["event_risk"] = clf.classify_multiple_faces()
            merged_mf_kept.append(row)

        head_events = merged_head_kept
        eye_events = merged_eye_kept
        face_missing_events = merged_fm_kept
        multi_face_events = merged_mf_kept

        report_only_high_risk = self.config.REPORT_ONLY_HIGH_RISK
        if report_only_high_risk:
            head_events = [e for e in head_events if e.get("event_risk") == "high_risk"]
            eye_events = [e for e in eye_events if e.get("event_risk") == "high_risk"]
            face_missing_events = [
                e for e in face_missing_events if e.get("event_risk") == "high_risk"
            ]
            if diag:
                debug_logger.debug(
                    f"After high-risk filter → "
                    f"head:{len(head_events)}, eye:{len(eye_events)}, "
                    f"face_miss:{len(face_missing_events)}"
                )

        gestures: List[Dict] = []

        if head_events:
            if diag:
                debug_logger.debug(f"Head events: {len(head_events)}")
            gestures.append(
                self._build_gesture_entry(
                    "head_movement",
                    head_events,
                    direction_prefix="head_",
                )
            )

        if eye_events:
            if diag:
                debug_logger.debug(f"Eye events: {len(eye_events)}")
            gestures.append(
                self._build_gesture_entry(
                    "eye_movement",
                    eye_events,
                    direction_prefix="gaze_",
                )
            )

        if face_missing_events:
            if diag:
                debug_logger.debug(f"Face missing events: {len(face_missing_events)}")
            gestures.append(
                self._build_gesture_entry(
                    "face_missing",
                    face_missing_events,
                    direction_value="none",
                    use_event_intensity=False,
                    confidence_default=1.0,
                )
            )

        if multi_face_events:
            if diag:
                debug_logger.debug(f"Multiple faces events: {len(multi_face_events)}")
            gestures.append(
                self._build_gesture_entry(
                    "multiple_faces",
                    multi_face_events,
                    direction_value="none",
                    use_event_intensity=False,
                    confidence_default=0.9,
                )
            )

        if object_gestures:
            gestures.extend(object_gestures)

        return {
            "session_id": session_id,
            "status":     "success",
            "message":    "Video processed successfully",
            "analysis": {
                "gestures":        gestures,
                "thresholds_used": thresholds,
                "processing_metadata": {
                    "processing_time_sec": round(processing_time, 2),
                    "video_duration_sec":  round(video_duration, 2),
                    "frames_processed":    frames_processed,
                    "fps_source":    round(fps_source, 1),
                    "fps_target":    float(self.config.TARGET_FPS),
                    "fps_sampled":   fps_sampled,
                    "fps":           round(fps_source, 1),
                },
            },
        }

    def _build_gesture_entry(
        self,
        name: str,
        events: List[Dict[str, Any]],
        *,
        direction_prefix: Optional[str] = None,
        direction_value: Optional[Any] = None,
        use_event_intensity: bool = True,
        confidence_default: float = 0.0,
    ) -> Dict[str, Any]:
        def _occurrence_row(ev: Dict[str, Any]) -> Dict[str, Any]:
            row = {
                "timestamp":  seconds_to_mmss(ev["timestamp"]),
                "duration":   round(float(ev["duration"]), 1),
                "direction": (
                    (
                        str(ev.get("direction", "") or "").strip()
                        or str(ev.get("type", "")).replace(direction_prefix, "")
                    )
                    if direction_prefix is not None
                    else (
                        ev["direction"]
                        if ev.get("direction") is not None
                        else direction_value
                    )
                ),
                "intensity": (
                    round(float(ev["intensity"]), 1)
                    if use_event_intensity
                    else 0.0
                ),
                "confidence": round(
                    float(ev.get("confidence", confidence_default)), 2
                ),
                "velocity":   round(self._get_event_velocity(ev), 2),
                "velocity_label": str(
                    ev.get("velocity_label")
                    or ev.get("velocity")
                    or "slow",
                ),
                "type":       str(ev.get("type", "")),
            }
            sev = ev.get("face_missing_severity")
            if sev is not None:
                row["severity"] = str(sev)
            dcv = ev.get("detector_conf_velocity")
            if dcv is not None:
                row["detector_conf_velocity"] = float(dcv)
            adc = ev.get("avg_detector_confidence")
            if adc is not None:
                row["avg_detector_confidence"] = float(adc)
            er = ev.get("event_risk")
            if er is not None:
                row["event_risk"] = str(er)
            return row

        return {
            "name": name,
            "occurrence": [_occurrence_row(event) for event in events],
        }

    def _get_event_velocity(self, event: Dict[str, Any]) -> float:
        # Accepts both numeric velocity and legacy string labels.
        raw = event.get("velocity_deg_s", event.get("velocity", 0.0))
        try:
            return float(raw)
        except (TypeError, ValueError):
            return 0.0

    def cleanup(self) -> None:
        self.detection_service.cleanup()
        debug_logger.info("VideoProcessingService cleaned up")
