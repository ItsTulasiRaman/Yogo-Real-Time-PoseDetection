# Yogo · Real-time yoga pose feedback

A webcam can recognize Warrior II even when your arms are at different angles. I wanted to see what a pose classifier could tell me about individual joints while I moved.

I adapted [FPT-ThaiTuan’s pose correction project](https://github.com/FPT-ThaiTuan/Detect-Yoga-Poses-And-Correction-In-Real-Time-Using-Machine-Learning-Algorithms) to use the default webcam. The demo checks that the camera opens and stops if it can no longer read a frame.

<img src="https://github.com/FPT-ThaiTuan/Detect-Yoga-Poses-And-Correction-In-Real-Time-Using-Machine-Learning-Algorithms/assets/105273233/56ed37d9-3ff6-4c18-b63b-f58f648b6fbf" width="640" alt="Warrior II with angle feedback drawn at the shoulders, elbows, hips and knees">

*Feedback overlay from the original project.*

## How the feedback works

MediaPipe locates the body landmarks in each frame. An SVM with an RBF kernel uses 12 joint angles to choose among downward dog, goddess, plank, tree and Warrior II.

[The webcam loop](./demo.py) then compares each angle with the [reference for that pose](./teacher_yoga/angle_teacher_yoga.csv). A joint within 30° of its reference gets an `OK` label. Outside that range, `more` or `less` shows which way the angle differs. Camera position affects those measurements, so the labels are approximate.

## Reading the results

The repository includes 1,045 training examples and 465 test examples derived from the [Yoga Poses Dataset](https://www.kaggle.com/datasets/niharika41298/yoga-poses-dataset). The original confusion matrix shows **455 correct predictions out of 465**. Five of the ten errors came from goddess poses. These numbers measure pose recognition only. The quality of the joint feedback needs a separate evaluation.

<details>
<summary>View the original confusion matrix and classification report</summary>

![Confusion matrix with true labels on rows](https://github.com/FPT-ThaiTuan/Detect-Yoga-Poses-And-Correction-In-Real-Time-Using-Machine-Learning-Algorithms/assets/105273233/46ab847e-9868-41b4-b488-d3ec31f51373)

![Original classification report](https://github.com/FPT-ThaiTuan/Detect-Yoga-Poses-And-Correction-In-Real-Time-Using-Machine-Learning-Algorithms/assets/105273233/ef300e3d-55e7-4d32-9f66-cf1ee9e59e45)

The original report passes predictions first in [utils.py](./utils.py), which swaps precision and recall. The heatmap in [main.py](./main.py) uses the true labels first.

</details>

## Try it locally

Use Python 3.11 with a webcam and a MediaPipe release that includes `mp.solutions.pose`.

```bash
python -m pip install mediapipe==0.10.21 pandas scikit-learn matplotlib seaborn
python main.py
```

Close the confusion matrix window to start the camera. Press **q** in the video window to quit.
