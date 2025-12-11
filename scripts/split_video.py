import subprocess
import os


def split_video_ffmpeg(input_path, output1_path, output2_path):
    """
    Split video using FFmpeg (more reliable than OpenCV)
    """

    # Check if input file exists
    if not os.path.exists(input_path):
        print(f"Error: Input file '{input_path}' not found")
        return

    print("Splitting video using FFmpeg...")

    # Extract clip 1: 7-17 seconds (10 seconds duration)
    print("\nCreating clip 1 (7-17s)...")
    cmd1 = [
        "ffmpeg",
        "-ss",
        "00:00:07",  # Start at 7 seconds (before -i for faster seek)
        "-i",
        input_path,
        "-t",
        "10",  # Duration: 10 seconds (17-7=10)
        "-c:v",
        "libx264",  # Re-encode video with H.264
        "-c:a",
        "aac",  # Re-encode audio with AAC
        "-y",  # Overwrite output file
        output1_path,
    ]

    result1 = subprocess.run(cmd1, capture_output=True, text=True)
    if result1.returncode == 0:
        print(f"✓ Clip 1 saved to: {output1_path}")
    else:
        print(f"✗ Error creating clip 1: {result1.stderr}")

    # Extract clip 2: 18-28 seconds (10 seconds duration)
    print("\nCreating clip 2 (18-28s)...")
    cmd2 = [
        "ffmpeg",
        "-ss",
        "00:00:18",  # Start at 18 seconds (before -i for faster seek)
        "-i",
        input_path,
        "-t",
        "10",  # Duration: 10 seconds (28-18=10)
        "-c:v",
        "libx264",  # Re-encode video with H.264
        "-c:a",
        "aac",  # Re-encode audio with AAC
        "-y",  # Overwrite output file
        output2_path,
    ]

    result2 = subprocess.run(cmd2, capture_output=True, text=True)
    if result2.returncode == 0:
        print(f"✓ Clip 2 saved to: {output2_path}")
    else:
        print(f"✗ Error creating clip 2: {result2.stderr}")

    print("\n✓ Video split complete!")


def split_video_opencv_fallback(input_path, output1_path, output2_path):
    """
    Fallback method using OpenCV with XVID codec
    """
    import cv2

    print("Splitting video using OpenCV (XVID codec)...")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print("Error: Cannot open video file")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Use XVID codec (most compatible)
    fourcc = cv2.VideoWriter_fourcc(*"XVID")

    # Change extension to .avi for XVID
    output1_avi = output1_path.replace(".mp4", ".avi")
    output2_avi = output2_path.replace(".mp4", ".avi")

    start1_frame = int(7 * fps)
    end1_frame = int(17 * fps)
    start2_frame = int(18 * fps)
    end2_frame = int(28 * fps)

    out1 = cv2.VideoWriter(output1_avi, fourcc, fps, (width, height))
    out2 = cv2.VideoWriter(output2_avi, fourcc, fps, (width, height))

    if not out1.isOpened() or not out2.isOpened():
        print("Error: Cannot create output video files")
        cap.release()
        return

    frame_num = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if start1_frame <= frame_num < end1_frame:
            out1.write(frame)

        if start2_frame <= frame_num < end2_frame:
            out2.write(frame)

        frame_num += 1

    cap.release()
    out1.release()
    out2.release()

    print(f"✓ Clip 1 saved to: {output1_avi}")
    print(f"✓ Clip 2 saved to: {output2_avi}")


# Main execution
if __name__ == "__main__":
    input_video = "assets/stream/camera_danger_zone.mp4"

    # Try FFmpeg first (recommended)
    try:
        split_video_ffmpeg(input_video, "clip1_7-17s.mp4", "clip2_18-28s.mp4")
    except FileNotFoundError:
        print("\nFFmpeg not found. Installing: sudo apt install ffmpeg")
        print("Or trying OpenCV fallback...\n")
        split_video_opencv_fallback(input_video, "clip1_7-17s.mp4", "clip2_18-28s.mp4")
