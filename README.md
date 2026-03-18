# 💪 Pushups Counter (AI + Computer Vision)

Pushups Counter is a real-time AI fitness system built using **Python 🐍, OpenCV 🎥, and YOLOv8 Pose 🤖**.

The system detects human body keypoints and counts pushups based on shoulder movement using pose estimation.

---

## 🚀 Features

- 🎯 Real-time pushup detection
- 🧍 Multi-person tracking
- 🧠 YOLOv8 Pose keypoint detection
- 🔄 Smooth keypoint tracking
- 📊 Automatic pushup counting
- 🎨 Skeleton + keypoint visualization
- ⚡ Fast and accurate performance

---

## 🛠️ Technologies Used

- Python 🐍
- OpenCV 🎥
- NumPy 🔢
- YOLOv8 (Ultralytics) 🤖

---

## 📂 Project Structure

Pushups-Counter/
│── pushups_counter.py
│── requirements.txt
│── README.md
│── LICENSE
│── yolov8n-pose.pt   (auto-download / optional)

---

## 📦 Requirements

Install all dependencies:

pip install opencv-python numpy ultralytics

Or:

pip install -r requirements.txt

---

## ▶️ How to Run

python pushups_counter.py

---

## 🎮 Controls

- Press ENTER ⏎ → Exit  
- Press ESC → Exit  

---

## 🧠 How It Works

- YOLOv8 detects human body keypoints  
- Shoulder position is tracked  
- Movement is analyzed (Up ↔ Down)  
- When full motion is completed → count increases  

---

## 📸 Output

- Live camera feed  
- Skeleton tracking  
- Real-time pushup counter  

---

## ⚙️ System Requirements

- Webcam 🎥  
- Python 3.8+  
- 4GB RAM (8GB recommended)  

---

## 📌 Future Improvements

- 🏋️ Multiple exercise detection (Squats, Sit-ups)
- 📱 Mobile app integration
- 📊 Performance analytics
- 🎯 Form correction system

---

## 👨‍💻 Author

Sam Wilson  

🔗 https://github.com/rsamwilson2323-cloud  
🔗 LinkedIn: https://www.linkedin.com/in/sam-wilson-14b554385  

---

## 📜 License

This project is licensed under the MIT License.

---

## ⭐ Support

If you like this project, give it a ⭐ on GitHub!
