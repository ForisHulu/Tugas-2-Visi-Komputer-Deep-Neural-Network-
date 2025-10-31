# app.py - Run this on your local machine
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load your trained model
model = load_model('gender_classification_vgg16.h5')

# Load the Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Define labels
labels = {0: 'Female', 1: 'Male'}

def classify_image(image_path):
    """Classifies a single image from a file path."""
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    for (x, y, w, h) in faces:
        face_img = img[y:y+h, x:x+w] # Crop the face
        face_resized = cv2.resize(face_img, (150, 150))
        face_normalized = face_resized / 255.0
        face_reshaped = np.reshape(face_normalized, (1, 150, 150, 3))

        # Predict
        prediction = model.predict(face_reshaped)
        gender_label = labels[int(prediction > 0.5)]

        # Draw rectangle and put text
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(img, gender_label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    cv2.imshow('Gender Classification', img)
    print("Press any key to close the window.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def classify_webcam():
    """Classifies gender from a live webcam feed."""
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)

        for (x, y, w, h) in faces:
            face_img = frame[y:y+h, x:x+w]
            face_resized = cv2.resize(face_img, (150, 150))
            face_normalized = face_resized / 255.0
            face_reshaped = np.reshape(face_normalized, (1, 150, 150, 3))

            prediction = model.predict(face_reshaped)
            gender_label = labels[int(prediction > 0.5)]

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, gender_label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow('Webcam - Press "q" to quit', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    choice = input("Choose mode: (1) Webcam or (2) Upload Image: ")
    if choice == '1':
        classify_webcam()
    elif choice == '2':
        path = input("Enter the image file path: ")
        classify_image(path)
    else:
        print("Invalid choice.")