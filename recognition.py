import face_recognition
import cv2
import pickle
from threading import Thread
import numpy as np

# Threaded video stream class


class VideoStream:
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src)
        self.ret, self.frame = self.stream.read()
        self.running = True
        self.thread = Thread(target=self.update)  
        self.thread.start()

    def update(self):
        while self.running:
            self.ret, self.frame = self.stream.read()

    def read(self):
        return self.ret, self.frame

    def stop(self):
        self.running = False
        self.thread.join()
        self.stream.release()


# Load reference names
try:
    with open("ref_name.pkl", "rb") as f:
        ref_dict = pickle.load(f)
except FileNotFoundError:
    print("Reference names file not found.")
    ref_dict = {}

# Load face encodings
try:
    with open("ref_embed.pkl", "rb") as f:
        embed_dict = pickle.load(f)
except FileNotFoundError:
    print("Face encodings file not found.")
    embed_dict = {}

# Build known encodings and labels
known_face_encodings = []
known_face_names = []

for ref_id, embeds in embed_dict.items():
    known_face_encodings.extend(embeds)
    known_face_names.extend([ref_id] * len(embeds))

if not known_face_encodings:
    print("No known faces to compare. Exiting.")
    exit()

video_stream = VideoStream()
cv2.namedWindow("Video", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Video", cv2.WND_PROP_TOPMOST, 1)

process_frame = True
font = cv2.FONT_HERSHEY_SIMPLEX

while True:
    ret, frame = video_stream.read()
    if not ret:
        print("Failed to capture frame.")
        break

    display_frame = frame.copy()

    if process_frame:
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(
            rgb_small_frame, face_locations)

        face_names = []

        for face_encoding in face_encodings:
            distances = face_recognition.face_distance(
                known_face_encodings, face_encoding)
            best_match_index = np.argmin(distances)
            if distances[best_match_index] < 0.45:  # stricter threshold
                name = ref_dict.get(
                    known_face_names[best_match_index], "Unknown")
            else:
                name = "Unknown"
            face_names.append(name)

    process_frame = not process_frame

    for (top, right, bottom, left), name in zip(face_locations, face_names):
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        cv2.rectangle(display_frame, (left, top),
                      (right, bottom), (0, 255, 0), 2)
        cv2.rectangle(display_frame, (left, bottom - 30),
                      (right, bottom), (0, 255, 0), cv2.FILLED)
        cv2.putText(display_frame, name, (left + 5, bottom - 8),
                    font, 0.8, (255, 255, 255), 2)

    cv2.imshow("Video", display_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_stream.stop()
cv2.destroyAllWindows()
