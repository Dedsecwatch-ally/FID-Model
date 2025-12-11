import cv2
import torch
import argparse
import numpy as np
from PIL import Image
from torchvision import transforms
from model import AgeEstimator

def main(args):
    # Device setup
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Model
    model = AgeEstimator(num_bins=args.num_bins, pretrained=False)
    try:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"Loaded model from {args.model_path}")
    except FileNotFoundError:
        print(f"Error: Model not found at {args.model_path}. Please train first.")
        return

    model = model.to(device)
    model.eval()

    # Face Detector (Haar Cascade)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Transforms (same as validation)
    # We need to manually define it since we are processing crops
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    # Open Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        print("Please check macOS System Settings -> Privacy & Security -> Camera.")
        return

    print("Starting inference. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)

        for (x, y, w, h) in faces:
            # Draw rectangle
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

            # Crop face
            # Add some padding
            pad = 10
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(frame.shape[1], x + w + pad)
            y2 = min(frame.shape[0], y + h + pad)
            
            face_img = frame[y1:y2, x1:x2]
            
            # Preprocess
            try:
                # Convert BGR to RGB
                face_pil = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
                input_tensor = transform(face_pil).unsqueeze(0).to(device)

                # Inference
                with torch.no_grad():
                    pred_age = model.predict_age(input_tensor)
                    age_val = pred_age.item()

                # Display Label
                label = f"Age: {int(age_val)}"
                cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)
            except Exception as e:
                print(f"Inference error: {e}")

        cv2.imshow('Age Detection (M2)', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="models/best_age_model.pth", help="Path to saved model")
    parser.add_argument("--img_size", type=int, default=224, help="Input image size")
    parser.add_argument("--num_bins", type=int, default=101, help="Number of age bins")
    
    args = parser.parse_args()
    main(args)
