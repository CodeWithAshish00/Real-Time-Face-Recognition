import cv2
import face_recognition
import pickle
import time

name = input("Enter name: ")
ref_id = input("Enter ID: ")

# Load or initialize reference name dictionary
try:
    with open("ref_name.pkl", "rb") as f:
        ref_dict = pickle.load(f)
except FileNotFoundError:
    ref_dict = {}

ref_dict[ref_id] = name

with open("ref_name.pkl", "wb") as f:
    pickle.dump(ref_dict, f)

# Load or initialize embeddings dictionary
try:
    with open("ref_embed.pkl", "rb") as f:
        embed_dict = pickle.load(f)
except FileNotFoundError:
    embed_dict = {}

webcam = cv2.VideoCapture(0)
if not webcam.isOpened():
    print("Webcam not detected.")
    exit()

cv2.namedWindow("Capturing", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Capturing", cv2.WND_PROP_TOPMOST, 1)

time.sleep(1)
saved_count = 0
print("Press 's' to capture your face (5 times total), or 'q' to quit.")

while saved_count < 5:
    ret, frame = webcam.read()
    if not ret:
        print("Failed to capture frame.")
        break

    cv2.imshow("Capturing", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small_frame)
        if face_locations:
            face_encodings = face_recognition.face_encodings(
                rgb_small_frame, face_locations)
            if face_encodings:
                face_encoding = face_encodings[0]
                embed_dict.setdefault(ref_id, []).append(face_encoding)
                saved_count += 1
                print(f"[{saved_count}/5] Face encoding saved.")
            else:
                print("No face encoding found. Try again.")
        else:
            print("No face detected. Try again.")

    elif key == ord('q'):
        print("Quitting.")
        break

webcam.release()
cv2.destroyAllWindows()

with open("ref_embed.pkl", "wb") as f:
    pickle.dump(embed_dict, f)

print("Face encoding process completed successfully.")
