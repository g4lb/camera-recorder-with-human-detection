import cv2
import os
import shutil
import subprocess
import sys
import numpy as np


class HumanDetection:
    def __init__(self, video_file):
        self.video_file = video_file
        self.net = cv2.dnn.readNetFromDarknet('yolo/yolov3.cfg', 'yolo/yolov3.weights')
        self.output_layers = self.net.getUnconnectedOutLayersNames()
        self.conf_threshold = 0.5
        self.nms_threshold = 0.4

    def detect_human(self):
        cap = cv2.VideoCapture(self.video_file)

        human_detected = False
        start_frame = None
        frame_number = 0  # The first frame is 1
        output_files = []

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            frame_number += 1
            height, width, _ = frame.shape

            blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
            self.net.setInput(blob)
            outs = self.net.forward(self.output_layers)

            class_ids = []
            confidences = []
            boxes = []

            for out in outs:
                for detection in out:
                    scores = detection[5:]
                    class_id = np.argmax(scores)
                    confidence = scores[class_id]
                    if class_id == 0 and confidence > self.conf_threshold:
                        center_x = int(detection[0] * width)
                        center_y = int(detection[1] * height)
                        w = int(detection[2] * width)
                        h = int(detection[3] * height)
                        x = int(center_x - w / 2)
                        y = int(center_y - h / 2)

                        boxes.append([x, y, w, h])
                        confidences.append(float(confidence))
                        class_ids.append(class_id)

            indexes = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_threshold, self.nms_threshold)

            if len(indexes) > 0:
                if not human_detected:
                    human_detected = True
                    start_frame = frame_number
            else:
                if human_detected:
                    human_detected = False
                    self.save_segment(start_frame, frame_number - 1, output_files)

        # The person is still in view when the video ends
        if human_detected:
            self.save_segment(start_frame, frame_number, output_files)

        cap.release()

        return output_files

    def save_segment(self, start_frame, end_frame, output_files):
        if start_frame == end_frame:
            print(f"Human detected only in frame {start_frame}. Skipping output video.")
            return

        print(f"Human detected from frame {start_frame} to {end_frame}")
        output_file = self.write_output_video(start_frame, end_frame)
        if output_file is not None:
            output_files.append(output_file)

    def write_output_video(self, start_frame, end_frame):
        output_dir = 'output'
        os.makedirs(output_dir, exist_ok=True)

        # The start frame makes the name unique for each clip of a video
        video_name = os.path.splitext(os.path.basename(self.video_file))[0]
        output_file = os.path.join(output_dir, f"{video_name}_{start_frame}_human.mp4")

        cap = cv2.VideoCapture(self.video_file)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        start_time = (start_frame - 1) / fps
        duration = (end_frame - start_frame + 1) / fps

        result = subprocess.run([
            'ffmpeg', '-y', '-loglevel', 'error',
            '-ss', f'{start_time:.3f}', '-i', self.video_file,
            '-t', f'{duration:.3f}', '-c', 'copy', output_file,
        ])
        if result.returncode != 0:
            print(f"ffmpeg could not write {output_file}", file=sys.stderr)
            return None

        return output_file


def process_videos():
    if shutil.which('ffmpeg') is None:
        sys.exit("ffmpeg was not found. Install it and make sure it is on your PATH.")

    # Create the output folder if it doesn't exist
    if not os.path.exists('output'):
        os.makedirs('output')

    # Get a list of video files in the records folder
    video_files = [
        f for f in os.listdir('records')
        if os.path.isfile(os.path.join('records', f)) and f.lower().endswith('.mp4')
    ]

    # Process each video file
    for video_file in video_files:
        full_path = os.path.join('records', video_file)
        print(f"Processing video: {full_path}")

        # Create an instance of HumanDetection and detect humans in the video
        detector = HumanDetection(full_path)
        output_files = detector.detect_human()

        if len(output_files) > 0:
            print("Output files:")
            for output_file in output_files:
                print(output_file)


if __name__ == '__main__':
    process_videos()
