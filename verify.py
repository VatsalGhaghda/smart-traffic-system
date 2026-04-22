"""Quick end-to-end verification script."""
import config
print("Config OK")
print(f"Video: {config.VIDEO_SOURCE}")
print(f"Lanes: {list(config.LANE_ROI_DEFINITIONS.keys())}")

from vision_engine.roi_manager import ROIManager
roi = ROIManager()

from vision_engine.detector import VehicleDetector
det = VehicleDetector()

from vision_engine.video_source import VideoSource
vs = VideoSource(loop=True)
vs.open()
fd = vs.read_single_frame()
print(f"Frame: {fd.width}x{fd.height}")

dr = det.detect(fd)
vehicles = dr.detections
print(f"Vehicles detected: {len(vehicles)}")
for v in vehicles[:5]:
    cx, cy = v["bbox"].centroid
    lane = roi.assign_lane((cx, cy))
    cn = v["class_name"]
    cf = v["confidence"]
    print(f"  {cn}({cf:.2f}) at ({cx:.0f},{cy:.0f}) -> {lane}")

vs.close()
print("\nALL SYSTEMS GO!")
