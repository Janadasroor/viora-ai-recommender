import subprocess
import os

def extract_frames_ffmpeg(video_path, output_dir="frames", fps=1):
    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-i", video_path,
        "-vf", f"fps={fps}",
        os.path.join(output_dir, "frame_%04d.jpg")
    ]
    subprocess.run(cmd, check=True)
    return sorted([os.path.join(output_dir, f) for f in os.listdir(output_dir)])
