import numpy as np
from supervision import ByteTrack, Detections
from loguru import logger


class PlayerTracker:
    """Player tracking using ByteTrack via Supervision"""

    def __init__(self, track_thresh: float = 0.5, match_thresh: float = 0.8):
        self.tracker = ByteTrack(
            track_activation_threshold=track_thresh,
            minimum_matching_threshold=match_thresh,
        )
        self.track_history = {}
        logger.info("PlayerTracker initialized with ByteTrack")

    def update(self, detections: list[dict], frame_shape: tuple) -> list[dict]:
        if not detections:
            return []

        bboxes = np.array([d["bbox"] for d in detections], dtype=np.float32)
        confs  = np.array([d["confidence"] for d in detections], dtype=np.float32)
        cls    = np.array([d["class"] for d in detections], dtype=int)

        sv_dets = Detections(xyxy=bboxes, confidence=confs, class_id=cls)
        tracked = self.tracker.update_with_detections(sv_dets)

        results = []
        for i, track_id in enumerate(tracked.tracker_id):
            bbox = tracked.xyxy[i].tolist()
            if track_id not in self.track_history:
                self.track_history[track_id] = []
            cx = int((bbox[0] + bbox[2]) / 2)
            cy = int((bbox[1] + bbox[3]) / 2)
            self.track_history[track_id].append((cx, cy))

            results.append({
                "track_id": int(track_id),
                "bbox": bbox,
                "confidence": float(tracked.confidence[i]),
                "center": (cx, cy),
            })

        logger.debug(f"Tracking {len(results)} players")
        return results

    def get_trail(self, track_id: int) -> list[tuple]:
        return self.track_history.get(track_id, [])

    def reset(self):
        self.track_history.clear()
        logger.info("Tracker reset")