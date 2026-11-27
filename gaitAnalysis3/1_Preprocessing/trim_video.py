import cv2
import math
from moviepy.video.io.ffmpeg_tools import ffmpeg_extract_subclip

def filter_video(video_path, output_path, start_frame, end_frame):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    n_frames = (int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
     
    for i in range(n_frames):
        ret, frame = cap.read()
        if not ret:
            break
        if i >= start_frame and i <= end_frame:
            out.write(frame)

    cap.release()
    out.release()

video_path = 'A:/Uni hdd/Thesis/DLC/Videos/firebug/firebug.avi'
output_path = 'A:/Uni hdd/Thesis/DLC/Videos/firebug/firebug_cropped.avi'
start_frame = 33
end_frame = 156
filter_video(video_path, output_path, start_frame, end_frame)

# ffmpeg_extract_subclip(video_path, 0.5, 3.1, output_path)