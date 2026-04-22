import cv2
from config import VIDEO_SOURCE, FRAME_WIDTH, FRAME_HEIGHT

def main():
    print(f"Loading video: {VIDEO_SOURCE}")
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read the video file. Check config.py VIDEO_SOURCE.")
        return

    # Resize frame to match what the system processes
    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
    original_frame = frame.copy()
    points = []

    print("\n--- ROI HELPER TOOL ---")
    print("1. A window will pop up showing the first frame of your video.")
    print("2. Left-Click exactly 4 times to draw the corners of a lane.")
    print("3. The exact coordinates will be printed in your console.")
    print("4. Press 'c' to clear the current drawing.")
    print("5. Press 'q' to quit the tool when you are done.\n")

    def mouse_callback(event, x, y, flags, param):
        nonlocal frame
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
            
            # Draw line between previous point and current point
            if len(points) > 1:
                cv2.line(frame, points[-2], points[-1], (0, 255, 0), 2)
            
            # If 4 points clicked, close the polygon and print
            if len(points) == 4:
                cv2.line(frame, points[-1], points[0], (0, 255, 0), 2)
                cv2.fillPoly(frame, [__import__('numpy').array(points)], (0, 100, 0))
                print("\n✅ Successfully drew a 4-point lane!")
                print("==> Copy this line into your config.py:")
                print(f"\"polygon\": {points},")
                points.clear() # Reset for the next lane

            cv2.imshow("ROI Helper", frame)

    cv2.namedWindow("ROI Helper")
    cv2.setMouseCallback("ROI Helper", mouse_callback)
    cv2.imshow("ROI Helper", frame)

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            print("Cleared drawing.")
            points.clear()
            frame = original_frame.copy()
            cv2.imshow("ROI Helper", frame)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
