import cv2
import os

def camera_multiple_frames_capture(cam, num_frames, junk_folder, last_frame_name):
    """
    Capture a burst of frames from the given camera, save all but the last
    into the specified 'junk' folder and save the last frame under the given name.
    
    :param cam:        OpenCV VideoCapture object
    :param num_frames: Number of frames to capture
    :param junk_folder: Path to folder where non-final frames will be saved
    :param last_frame_name: Filename for saving the final frame
    :return: List of captured frames (as NumPy arrays)
    """
    # Warm up the camera
    for _ in range(5):
        cam.read()

    frames = []
    for i in range(num_frames):
        ret, frame = cam.read()
        if not ret:
            print(f"[ERROR] Frame {i} grab failed, stopping.")
            break
        frames.append(frame)
        cv2.imshow("Camera Test", frame)
        if cv2.waitKey(50) & 0xFF == ord('q'):
            print("[INFO] Capture interrupted by user.")
            break

    cv2.destroyAllWindows()

    # Ensure junk folder exists
    if not os.path.exists(junk_folder):
        os.makedirs(junk_folder)

    # Save frames
    if frames:
        # Save the last frame with the provided name
        cv2.imwrite(last_frame_name, frames[-1])
        # Save all others into junk_folder
        for idx, img in enumerate(frames[:-1]):
            cv2.imwrite(os.path.join(junk_folder, f"capture_{idx:02d}.png"), img)
        print(f"[INFO] Saved {len(frames)-1} frames to '{junk_folder}' and last frame as '{last_frame_name}'.")
    else:
        print("[WARN] No frames captured.")

    return frames

def main():
    CAMERA_INDEX = 0
    NUM_FRAMES = 10
    JUNK_FOLDER = "camera_junk"
    LAST_FRAME_NAME = "camera_last_frame.png"

    # Open the camera
    cam = cv2.VideoCapture(CAMERA_INDEX)
    if not cam.isOpened():
        print(f"[ERROR] Cannot open camera index {CAMERA_INDEX}")
        return

    # Optional: set resolution (uncomment if desired)
    # cam.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    # cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("[INFO] Starting camera test...")
    frames = camera_multiple_frames_capture(cam, NUM_FRAMES, JUNK_FOLDER, LAST_FRAME_NAME)
    print(f"[INFO] Captured {len(frames)} frames.")

    cam.release()

if __name__ == "__main__":
    main()
