import cv2
import numpy as np
from loguru import logger


class CourtMapper:
    """Court mapping using OpenCV homography"""

    # Standard basketball court dimensions in feet
    COURT_WIDTH  = 50.0
    COURT_LENGTH = 94.0

    def __init__(self, court_width_px: int = 500, court_length_px: int = 940):
        self.court_width_px  = court_width_px
        self.court_length_px = court_length_px
        self.homography_matrix = None
        logger.info("CourtMapper initialized")

    def calibrate(self, image_points: np.ndarray, court_points: np.ndarray):
        """
        image_points: 4+ points in the camera image (pixels)
        court_points: corresponding points on the court map (pixels)
        """
        self.homography_matrix, status = cv2.findHomography(
            image_points, court_points, cv2.RANSAC, 5.0
        )
        inliers = int(status.sum()) if status is not None else 0
        logger.info(f"Homography calibrated — inliers: {inliers}")
        return self.homography_matrix

    def image_to_court(self, point: tuple) -> tuple:
        if self.homography_matrix is None:
            raise RuntimeError("CourtMapper not calibrated. Call calibrate() first.")
        pt = np.array([[point]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.homography_matrix)
        x, y = transformed[0][0]
        return (float(x), float(y))

    def map_players(self, tracked_players: list[dict]) -> list[dict]:
        mapped = []
        for player in tracked_players:
            cx, cy = player["center"]
            try:
                court_x, court_y = self.image_to_court((cx, cy))
                mapped.append({**player, "court_position": (court_x, court_y)})
            except RuntimeError as e:
                logger.warning(str(e))
                mapped.append({**player, "court_position": None})
        return mapped

    def draw_court_map(self, players: list[dict]) -> np.ndarray:
        canvas = np.ones((self.court_length_px, self.court_width_px, 3),
                         dtype=np.uint8) * 255
        cv2.rectangle(canvas, (10, 10),
                      (self.court_width_px - 10, self.court_length_px - 10),
                      (0, 0, 0), 2)
        for p in players:
            pos = p.get("court_position")
            if pos:
                cx, cy = int(pos[0]), int(pos[1])
                cv2.circle(canvas, (cx, cy), 8, (0, 0, 255), -1)
                cv2.putText(canvas, str(p["track_id"]), (cx + 10, cy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        return canvas