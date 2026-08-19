import os
import subprocess
import sys
import imageio_ffmpeg

def get_ffmpeg_path():
    """Get the path to the ffmpeg executable installed via imageio-ffmpeg."""
    return imageio_ffmpeg.get_ffmpeg_exe()

def generate_dummy_video(ffmpeg_path, output_path, duration=60):
    """Generates a synthetic test video (color bars + sine wave beep) using ffmpeg."""
    print(f"Generating synthetic test video ({duration}s) at {output_path}...")
    cmd = [
        ffmpeg_path, "-y", "-f", "lavfi", "-i", f"testsrc=duration={duration}:size=1920x1080:rate=30",
        "-f", "lavfi", "-i", f"sine=frequency=1000:duration={duration}",
        "-pix_fmt", "yuv420p",
        "-c:v", "libx264", "-c:a", "aac", output_path
    ]
    subprocess.run(cmd, check=True)

def slice_video(ffmpeg_path, input_path, output_dir, resolution, height, bitrate):
    """Slices a video into 2-second Fragmented MP4 chunks for a specific resolution."""
    print(f"Slicing {resolution} chunks...")
    res_dir = os.path.join(output_dir, resolution)
    os.makedirs(res_dir, exist_ok=True)
    
    # The output format will be chunk_00.m4s, chunk_01.m4s, etc.
    output_pattern = os.path.join(res_dir, "chunk_%02d.m4s")
    playlist_pattern = os.path.join(res_dir, "playlist.m3u8")
    
    cmd = [
        ffmpeg_path, "-y", "-i", input_path,
        "-vf", f"scale=-2:{height}",
        "-pix_fmt", "yuv420p",
        "-c:v", "libx264", "-b:v", bitrate,
        "-g", "60", "-keyint_min", "60", "-sc_threshold", "0",
        "-c:a", "aac", "-b:a", "128k",
        "-f", "hls", "-hls_time", "2",
        "-hls_playlist_type", "vod",
        "-hls_segment_type", "fmp4",
        "-hls_fmp4_init_filename", os.path.join(res_dir, "init.mp4"),
        "-hls_segment_filename", output_pattern,
        playlist_pattern
    ]
    subprocess.run(cmd, check=True)

def main():
    print("--- NeuroStream Video Processor ---")
    
    # Automatically get the ffmpeg binary downloaded by pip
    ffmpeg_path = get_ffmpeg_path()
    print(f"Using built-in FFmpeg at: {ffmpeg_path}")

    # Setup directories
    base_dir = os.path.dirname(os.path.abspath(__file__))
    demo_dir = os.path.join(base_dir, "demo")
    os.makedirs(demo_dir, exist_ok=True)
    
    input_video = os.path.join(demo_dir, "input.mp4")
    
    # If the user hasn't provided a custom input.mp4, generate one automatically
    if not os.path.exists(input_video):
        print("No 'input.mp4' found in the demo directory.")
        generate_dummy_video(ffmpeg_path, input_video, duration=60)
    else:
        print(f"Found custom video: {input_video}")
        
    # Define our target bitrates and resolutions for adaptive streaming
    resolutions = [
        ("1080p", 1080, "4000k"),
        ("720p", 720, "2500k"),
        ("480p", 480, "1000k")
    ]
    
    # Process each resolution
    for res_name, height, bitrate in resolutions:
        slice_video(ffmpeg_path, input_video, demo_dir, res_name, height, bitrate)
        
    print("\n✅ Video slicing complete! Your chunks are ready in:")
    for res_name, _, _ in resolutions:
        print(f"  - videos/demo/{res_name}/")

if __name__ == "__main__":
    main()
