import cv2

from config import AppConfig
from src.detector import PersonDetector
from src.tracker import TableStateTracker
from src.analytics import TableAnalytics
from src.visualizer import FrameVisualizer


class DetectionPipeline:
    def __init__(self, cfg: AppConfig):
        self._cfg = cfg
        self._detector = PersonDetector(cfg.detection)
        self._tracker = TableStateTracker(cfg.tracker)
        self._analytics = TableAnalytics()
        self._visualizer = FrameVisualizer(cfg.visualization)

    def run(self) -> None:
        cap = cv2.VideoCapture(self._cfg.video.input_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open: {self._cfg.video.input_path}")
        zone = self._select_zone(cap)
        writer = self._make_writer(cap)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self._process(cap, writer, zone, fps)
        cap.release()
        writer.release()
        self._finalize()

    def _process(self, cap, writer, zone, fps) -> None:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            ts = idx / fps
            if idx % self._cfg.video.fps_process_every == 0:
                dets = self._detector.detect(frame)
                present = self._detector.is_person_in_zone(dets, zone)
                self._tracker.update(present, idx, ts)
            annotated = self._visualizer.draw(frame, zone, self._tracker.current_state, ts)
            writer.write(annotated)
            idx += 1
            if idx % 100 == 0:
                pct = idx / total * 100 if total else 0
                print(f"\rProcessing: {idx}/{total} frames ({pct:.1f}%)", end="", flush=True)
        print()

    def _select_zone(self, cap) -> tuple:
        if self._cfg.video.zone:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return tuple(self._cfg.video.zone)
        ret, frame = cap.read()
        if not ret:
            raise RuntimeError("Cannot read first frame.")
        zone = cv2.selectROI("Select table — press ENTER", frame, False, False)
        cv2.destroyAllWindows()
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return zone

    def _make_writer(self, cap) -> cv2.VideoWriter:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return cv2.VideoWriter(
            self._cfg.video.output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps, (w, h),
        )

    def _finalize(self) -> None:
        self._analytics.build(self._tracker.events)
        avg = self._analytics.compute_avg_wait_time()
        self._analytics.save_report(self._cfg.analytics_output)
        print(f"\nEvents: {len(self._tracker.events)}")
        print(f"Avg wait time: {avg:.2f} sec" if avg else "Not enough data.")
        print(f"Report: {self._cfg.analytics_output}")
        print(f"Video:  {self._cfg.video.output_path}")