"""
auto_setup.py — Automatic Video Download + ROI Auto-Detection

Downloads a free traffic intersection video and auto-detects lane ROIs
using YOLOv8 vehicle clustering on the first few frames.
No manual work needed!

Usage:
    python auto_setup.py
"""

import os
import sys
import json
import urllib.request
import ssl
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).parent))
import config


# ─────────────────────────────────────────────
# Step 1: Download a sample traffic video
# ─────────────────────────────────────────────

# Free Pexels traffic intersection videos (CC0 license, direct .mp4 links)
SAMPLE_VIDEOS = [
    {
        "name": "traffic_intersection_1.mp4",
        "url": "https://videos.pexels.com/video-files/2053100/2053100-sd_640_360_30fps.mp4",
        "description": "Traffic intersection from elevated angle — great for YOLO",
    },
    {
        "name": "traffic_intersection_2.mp4",
        "url": "https://videos.pexels.com/video-files/1448735/1448735-sd_640_360_24fps.mp4",
        "description": "City traffic intersection — side angle",
    },
]


def download_video(url: str, dest: Path) -> bool:
    """Download a video file from URL to destination path."""
    if dest.exists():
        print(f"  ✅ Video already exists: {dest.name}")
        return True
    
    print(f"  ⬇️  Downloading: {url}")
    print(f"     → Saving to: {dest}")
    
    try:
        # Create an SSL context that doesn't verify (for compatibility)
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SmartTraffic/1.0"
        })
        
        with urllib.request.urlopen(req, context=ctx) as resp:
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            chunk_size = 1024 * 256  # 256KB chunks
            
            with open(dest, "wb") as f:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = downloaded / total * 100
                        bar = "█" * int(pct // 5) + "░" * (20 - int(pct // 5))
                        print(f"\r     [{bar}] {pct:.0f}% ({downloaded//1024}KB / {total//1024}KB)", end="", flush=True)
            
            print(f"\n  ✅ Download complete: {dest.name} ({downloaded // 1024}KB)")
            return True
            
    except Exception as e:
        print(f"\n  ❌ Download failed: {e}")
        if dest.exists():
            dest.unlink()
        return False


# ─────────────────────────────────────────────
# Step 2: Auto-detect ROI lanes
# ─────────────────────────────────────────────

def auto_detect_rois(video_path: str, num_frames: int = 30):
    """
    Run YOLOv8 on the first N frames, collect all vehicle centroids,
    and use quadrant-based clustering to automatically define 4 lane ROIs.
    """
    import cv2
    import numpy as np
    
    print(f"\n🔍 Auto-detecting lane ROIs from: {video_path}")
    print(f"   Scanning first {num_frames} frames...")
    
    # Load YOLO
    from ultralytics import YOLO
    model = YOLO(config.YOLO_MODEL_PATH)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("  ❌ Cannot open video!")
        return None
    
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Resize to match config
    target_w, target_h = config.FRAME_WIDTH, config.FRAME_HEIGHT
    
    all_centroids = []
    all_bboxes = []
    vehicle_classes = {2, 3, 5, 7}  # car, motorcycle, bus, truck
    
    for i in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.resize(frame, (target_w, target_h))
        results = model.predict(source=frame, conf=0.25, verbose=False)
        
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls[0])
                if cls_id not in vehicle_classes:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                all_centroids.append((cx, cy))
                all_bboxes.append((x1, y1, x2, y2))
        
        if (i + 1) % 10 == 0:
            print(f"   Scanned {i+1}/{num_frames} frames, found {len(all_centroids)} vehicle detections")
    
    cap.release()
    
    if len(all_centroids) < 5:
        print("  ⚠️  Very few vehicles detected. Using full-frame quadrant ROIs.")
        return _quadrant_rois(target_w, target_h)
    
    centroids = np.array(all_centroids)
    print(f"\n   Total vehicle detections: {len(centroids)}")
    
    # Strategy: divide frame into quadrants and create ROIs around detected vehicle clusters
    # Find the center of the intersection (where detections are sparse = the actual intersection)
    mid_x = target_w / 2
    mid_y = target_h / 2
    
    # Define 4 approach lanes based on where vehicles cluster
    quadrants = {
        "lane_1": {"mask": (centroids[:, 0] < mid_x) & (centroids[:, 1] < mid_y), "direction": "north"},
        "lane_2": {"mask": (centroids[:, 0] >= mid_x) & (centroids[:, 1] < mid_y), "direction": "east"},
        "lane_3": {"mask": (centroids[:, 0] >= mid_x) & (centroids[:, 1] >= mid_y), "direction": "south"},
        "lane_4": {"mask": (centroids[:, 0] < mid_x) & (centroids[:, 1] >= mid_y), "direction": "west"},
    }
    
    rois = {}
    margin = 20  # pixel margin around cluster
    
    for lane_id, info in quadrants.items():
        mask = info["mask"]
        pts = centroids[mask]
        
        if len(pts) < 2:
            # Not enough detections in this quadrant, use full quadrant
            if lane_id == "lane_1":
                poly = [(0, 0), (int(mid_x), 0), (int(mid_x), int(mid_y)), (0, int(mid_y))]
            elif lane_id == "lane_2":
                poly = [(int(mid_x), 0), (target_w, 0), (target_w, int(mid_y)), (int(mid_x), int(mid_y))]
            elif lane_id == "lane_3":
                poly = [(int(mid_x), int(mid_y)), (target_w, int(mid_y)), (target_w, target_h), (int(mid_x), target_h)]
            else:
                poly = [(0, int(mid_y)), (int(mid_x), int(mid_y)), (int(mid_x), target_h), (0, target_h)]
        else:
            # Create a bounding box around the cluster of detections
            x_min = max(0, int(pts[:, 0].min()) - margin)
            x_max = min(target_w, int(pts[:, 0].max()) + margin)
            y_min = max(0, int(pts[:, 1].min()) - margin)
            y_max = min(target_h, int(pts[:, 1].max()) + margin)
            poly = [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]
        
        rois[lane_id] = {
            "polygon": poly,
            "direction": info["direction"],
            "pixel_per_meter": 8.0,
        }
        
        count = int(mask.sum())
        print(f"   {lane_id} ({info['direction']}): {count} detections → polygon {poly}")
    
    return rois


def _quadrant_rois(w: int, h: int) -> dict:
    """Fallback: divide frame into 4 quadrants."""
    mid_x, mid_y = w // 2, h // 2
    return {
        "lane_1": {"polygon": [(0, 0), (mid_x, 0), (mid_x, mid_y), (0, mid_y)], "direction": "north", "pixel_per_meter": 8.0},
        "lane_2": {"polygon": [(mid_x, 0), (w, 0), (w, mid_y), (mid_x, mid_y)], "direction": "east", "pixel_per_meter": 8.0},
        "lane_3": {"polygon": [(mid_x, mid_y), (w, mid_y), (w, h), (mid_x, h)], "direction": "south", "pixel_per_meter": 8.0},
        "lane_4": {"polygon": [(0, mid_y), (mid_x, mid_y), (mid_x, h), (0, h)], "direction": "west", "pixel_per_meter": 8.0},
    }


# ─────────────────────────────────────────────
# Step 3: Update config.py with new ROIs
# ─────────────────────────────────────────────

def update_config(video_path: str, rois: dict):
    """Update config.py with the new VIDEO_SOURCE and LANE_ROI_DEFINITIONS."""
    config_path = Path(__file__).parent / "config.py"
    content = config_path.read_text(encoding="utf-8")
    
    # Update VIDEO_SOURCE
    import re
    content = re.sub(
        r'VIDEO_SOURCE\s*=\s*str\(DATA_DIR\s*/\s*"[^"]*"\)',
        f'VIDEO_SOURCE = str(DATA_DIR / "{Path(video_path).name}")',
        content,
    )
    
    # Update LANE_ROI_DEFINITIONS
    roi_str = "LANE_ROI_DEFINITIONS = {\n"
    for lane_id, defn in rois.items():
        poly_str = str([tuple(p) for p in defn["polygon"]])
        roi_str += f'    "{lane_id}": {{\n'
        roi_str += f'        "polygon": {poly_str},\n'
        roi_str += f'        "direction": "{defn["direction"]}",\n'
        roi_str += f'        "pixel_per_meter": {defn["pixel_per_meter"]},\n'
        roi_str += f'    }},\n'
    roi_str += "}"
    
    content = re.sub(
        r'LANE_ROI_DEFINITIONS\s*=\s*\{[^}]*(?:\{[^}]*\}[^}]*)*\}',
        roi_str,
        content,
        flags=re.DOTALL,
    )
    
    config_path.write_text(content, encoding="utf-8")
    print(f"\n  ✅ config.py updated with new VIDEO_SOURCE and ROI definitions!")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("   🚦 Smart Traffic System — Auto Setup")
    print("=" * 60)
    
    data_dir = Path(config.DATA_DIR)
    data_dir.mkdir(exist_ok=True)
    
    # Check if custom video already exists
    existing = list(data_dir.glob("*.mp4"))
    
    if existing:
        print(f"\n📁 Found existing video(s): {[f.name for f in existing]}")
        use_existing = input("   Use existing video? (y/n): ").strip().lower()
        if use_existing == "y":
            video_path = str(existing[0])
            print(f"   Using: {video_path}")
        else:
            video_path = None
    else:
        video_path = None
    
    # Download if needed
    if video_path is None:
        print("\n📥 Downloading sample traffic video...")
        for video_info in SAMPLE_VIDEOS:
            dest = data_dir / video_info["name"]
            print(f"\n  Trying: {video_info['description']}")
            if download_video(video_info["url"], dest):
                video_path = str(dest)
                break
        
        if video_path is None:
            print("\n❌ Could not download any video. Please manually place a .mp4 file in:")
            print(f"   {data_dir}")
            return
    
    # Auto-detect ROIs
    rois = auto_detect_rois(video_path)
    if rois is None:
        print("❌ ROI detection failed.")
        return
    
    # Show preview
    print("\n" + "=" * 60)
    print("   📐 Auto-Detected Lane ROIs:")
    print("=" * 60)
    for lane_id, defn in rois.items():
        print(f"   {lane_id}: {defn['polygon']}  ({defn['direction']})")
    
    # Update config
    update_config(video_path, rois)
    
    # Show preview image
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        ret, frame = cap.read()
        cap.release()
        if ret:
            import numpy as np
            frame = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
            overlay = frame.copy()
            colors = [(50, 205, 50), (255, 165, 0), (0, 191, 255), (238, 130, 238)]
            for i, (lane_id, defn) in enumerate(rois.items()):
                poly = np.array(defn["polygon"], dtype=np.int32)
                cv2.fillPoly(overlay, [poly], colors[i % len(colors)])
            blended = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
            for i, (lane_id, defn) in enumerate(rois.items()):
                poly = np.array(defn["polygon"], dtype=np.int32)
                cv2.polylines(blended, [poly], True, colors[i % len(colors)], 2)
                M = cv2.moments(poly)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    cv2.putText(blended, lane_id, (cx - 30, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            preview_path = str(data_dir / "roi_preview.jpg")
            cv2.imwrite(preview_path, blended)
            print(f"\n  📸 ROI preview saved to: {preview_path}")
            
            # Try to show it
            cv2.imshow("Auto-Detected ROIs (press any key to close)", blended)
            print("   Press any key to close the preview window...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    except Exception as e:
        print(f"   (Preview skipped: {e})")
    
    print("\n" + "=" * 60)
    print("   ✅ Setup complete! Run the dashboard with:")
    print("      streamlit run dashboard/app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
