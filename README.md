# Driver Drowsiness Detection System

https://github.com/user-attachments/assets/1ad35938-2191-475e-860e-be55181f138d

A real-time driver drowsiness detection system built with Python, OpenCV and dlib. It watches the driver's face through a webcam, tracks the eyes, and plays an alarm when the eyes stay closed for too long.

## How it works

1. The webcam feed is read frame by frame using **OpenCV**.
2. **dlib** detects the face and finds 68 facial landmarks.
3. The landmarks around both eyes are used to calculate the **Eye Aspect Ratio (EAR)**. When the EAR stays below a threshold for too long, the eyes are considered closed.
4. **DeepFace** analyses the facial expression (emotion) in each frame as an extra signal.
5. An alarm (`music.wav`) is played through **pygame** to alert the driver.

## Tech stack

- Python 3
- OpenCV
- dlib
- SciPy
- imutils
- pygame
- DeepFace (with TensorFlow / tf-keras)

## Project structure

```
.
├── drowsiness.py     # main script
├── music.wav         # alarm sound
├── eye1.jpg          # sample images
├── eye2.png
├── eye3.jpg
├── requirements.txt
└── README.md
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/akshaykumar17-git/driver-drowsiness-detection.git
cd driver-drowsiness-detection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> Tested on Windows with Python 3.13 and TensorFlow 2.20.0. `dlib` can be tricky to install on some Python versions; if the install fails, try Python 3.10 or 3.11.

### 3. Download the facial landmark model

The model file is about 95 MB, so it is not included in this repository.

1. Download it from the official dlib site: <http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2>
2. Extract the `.bz2` archive.
3. Place `shape_predictor_68_face_landmarks.dat` in the same folder as `drowsiness.py`.

## Usage

Run the script from the project folder:

```bash
python drowsiness.py
```

- Your webcam window will open.
- Keep your eyes closed for a few seconds to trigger the alarm.
- Press **`q`** to quit.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No file 'music.wav' found` | Run the script from the project folder, not from another directory. |
| `module 'code' has no attribute ...` | Do not name your script `code.py`; it clashes with a Python standard library module. |
| `You have tensorflow ... requires tf-keras` | Install a matching version: `pip install tensorflow==2.20.0 "tf-keras>=2.20,<2.21"` |
| Webcam does not open | Close other apps using the camera and check camera permissions. |

## Author

**Akshay Kumar**
GitHub: [@akshaykumar17-git](https://github.com/akshaykumar17-git)
