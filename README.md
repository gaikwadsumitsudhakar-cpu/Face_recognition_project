# Face Detection & Recognition

Detects faces in images, videos or a webcam feed and labels known people.

## Setup
1. `pip install opencv-python numpy`
2. Download these from https://github.com/opencv/opencv_zoo/tree/main/models
   and keep them beside `face_app.py`:
   - `face_detection_yunet_2023mar.onnx`
   - `face_recognition_sface_2021dec.onnx`
3. Add photos, one face per photo (3 to 5 per person works well):

       known/
         Amit/1.jpg
         Amit/2.jpg
         Priya/1.jpg

## Run
    python face_app.py                      # webcam
    python face_app.py --source group.jpg   # image (saves result.jpg)
    python face_app.py --source clip.mp4    # video

## How it works
1. YuNet (a DNN) finds each face and five landmarks.
2. SFace aligns the face and turns it into an embedding of 128 numbers.
3. Cosine similarity compares it with the stored embeddings.
4. A score above 0.363 gets the name, otherwise "Unknown".

## Limitations
- Can be fooled by a printed photo (no liveness detection).
- Accuracy drops with poor light, blur or side views.