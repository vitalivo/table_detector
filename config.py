from dataclasses import dataclass, field


@dataclass
class VideoConfig:
    input_path: str = "video1.mp4"
    output_path: str = "output.mp4"
    fps_process_every: int = 3


@dataclass
class DetectionConfig:
    model_name: str = "yolov8n.pt"
    confidence_threshold: float = 0.4
    person_class_id: int = 0
    iou_overlap_threshold: float = 0.3


@dataclass
class TrackerConfig:
    empty_frames_to_confirm: int = 15
    occupied_frames_to_confirm: int = 3


@dataclass
class VisualizationConfig:
    color_empty: tuple = field(default_factory=lambda: (0, 255, 0))
    color_occupied: tuple = field(default_factory=lambda: (0, 0, 255))
    color_approach: tuple = field(default_factory=lambda: (0, 165, 255))
    font_scale: float = 0.7
    thickness: int = 2


@dataclass
class AppConfig:
    video: VideoConfig = field(default_factory=VideoConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    analytics_output: str = "analytics_report.txt"
