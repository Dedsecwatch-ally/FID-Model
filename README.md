# Face-based Age Detection (Apple Silicon M2)

A complete PyTorch repository for training an age detection model on the UTKFace dataset, optimized for macOS with Apple Silicon (M2/M3) using MPS acceleration.

## Features
- **MobileNetV2 Backbone**: Lightweight and fast.
- **MPS Acceleration**: Uses `torch.device("mps")` for GPU training and inference on Mac.
- **Real-time Inference**: Webcam demo with OpenCV face detection.
- **Age Binning**: Classification approach (0-9, 10-19, ...) with MAE evaluation.

## Installation

### Prerequisites
- macOS with Apple Silicon (M1/M2/M3)
- Miniforge (recommended) or Anaconda

### Setup Environment (Pip / Venv)
Since `conda` might not be available, you can use `pip`:

1. Create a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install torch torchvision opencv-python pandas scikit-learn matplotlib tqdm
   ```

### Setup Environment (Conda - Optional)
If you have Conda/Miniforge:
1. Create the environment:
   ```bash
   conda env create -f environment.yml
   conda activate age_detection_m2
   ```

## Data Preparation
1. Download the UTKFace dataset. You can use the helper script (if links are active) or download manually from [UTKFace](https://susanqq.github.io/UTKFace/).
2. Place the images in `data/UTKFace/`.
   - Expected structure: `data/UTKFace/*.jpg`
   - Filename format: `age_gender_race_date.jpg`

## Usage

### Training
Train the model from scratch.
```bash
python train_age.py --data_dir data/UTKFace --epochs 20 --batch_size 32 --lr 0.001
```
- Checkpoints are saved to `models/`.
- Logs training/validation Loss, Accuracy, and MAE.

### Evaluation
Evaluate the model on the validation set (or full set).
```bash
python eval.py --model_path models/best_age_model.pth --data_dir data/UTKFace
```
- Generates `confusion_matrix.png`.
- Prints Accuracy and MAE.

### Real-time Inference (Webcam)
Run the webcam demo.
```bash
python webcam_infer.py --model_path models/best_age_model.pth
```
- Press `q` to quit.
- Ensure you grant Terminal/IDE permission to access the Camera in System Settings.

## Testing
Run unit tests to verify components.
```bash
python -m unittest discover tests
```

## Troubleshooting
- **Camera Permission**: If `webcam_infer.py` fails to open the camera, go to `System Settings > Privacy & Security > Camera` and enable access for your terminal or IDE.
- **MPS Not Available**: The scripts will fallback to CPU if MPS is not detected. Ensure you have the nightly or correct PyTorch build for Mac.

## License
MIT
