# app.py
# AI Assistive Mobility Tool + Login Page (light skin theme)

import os
import tempfile
import numpy as np
import cv2
from PIL import Image
import gradio as gr
from ultralytics import YOLO
from moviepy.editor import VideoFileClip, concatenate_audioclips, AudioFileClip
from gtts import gTTS   # TTS for narration

# ---------------- Load YOLO Model ----------------
MODEL_PATH = os.environ.get("YOLO_WEIGHTS", "models/best.pt")
print("Loading model:", MODEL_PATH)
model = YOLO(MODEL_PATH)
print("Classes:", model.names)


# ---------------- Helpers ----------------
def boxes_to_json(result):
    boxes = []
    try:
        xyxy = result.boxes.xyxy.cpu().numpy()
        conf = result.boxes.conf.cpu().numpy()
        cls = result.boxes.cls.cpu().numpy().astype(int)
    except Exception:
        return boxes
    for i in range(len(conf)):
        boxes.append({
            "bbox": [float(x) for x in xyxy[i].tolist()],
            "confidence": float(conf[i]),
            "class_id": int(cls[i]),
            "label": model.names[int(cls[i])] if hasattr(model, "names") else str(int(cls[i])),
        })
    return boxes


def annotate_frame(frame, result):
    img = frame.copy()
    try:
        for b in result.boxes:
            x1, y1, x2, y2 = [int(x) for x in b.xyxy[0].tolist()]
            conf = float(b.conf[0])
            clsid = int(b.cls[0])
            label = model.names[clsid] if hasattr(model, "names") else str(clsid)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 120, 255), 2)
            cv2.putText(img, f"{label} {conf:.2f}", (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    except Exception:
        pass
    return img


# ---------------- Image Processing ----------------
def process_image(image_path, conf_threshold=0.25, resize_max=1280):
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    max_dim = max(w, h)
    if resize_max and max_dim > resize_max:
        scale = resize_max / max_dim
        img = img.resize((int(w * scale), int(h * scale)))
    frame = np.array(img)[:, :, ::-1]

    results = model.predict(source=frame, conf=conf_threshold, imgsz=resize_max, verbose=False)
    if len(results) == 0:
        return None, []
    r = results[0]
    dets = boxes_to_json(r)
    annotated = cv2.cvtColor(annotate_frame(frame, r), cv2.COLOR_BGR2RGB)
    return annotated, dets


# ---------------- Video Processing with Continuous Narration ----------------
def process_video(video_path, conf_threshold=0.25, resize_max=640):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if resize_max and max(width, height) > resize_max:
        scale = resize_max / max(width, height)
        width, height = int(width * scale), int(height * scale)

    temp_out = tempfile.mktemp(suffix=".mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(temp_out, fourcc, fps, (width, height))

    detections_summary = {"fps": fps, "frames": []}
    frame_idx = 0
    narration_clips = []
    spoken_seconds = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if resize_max and (frame.shape[1] != width or frame.shape[0] != height):
            frame = cv2.resize(frame, (width, height))

        results = model.predict(source=frame, conf=conf_threshold, imgsz=resize_max, verbose=False)
        if len(results) > 0:
            r = results[0]
            boxes = boxes_to_json(r)
            detections_summary["frames"].append({"frame_index": frame_idx, "detections": boxes})
            frame = annotate_frame(frame, r)

            if frame_idx % int(fps) == 0:
                labels = [det["label"] for det in boxes]
                if labels:
                    narration_text = f"At second {spoken_seconds}: detected " + ", ".join(set(labels))
                    tts = gTTS(narration_text)
                    narration_file = tempfile.mktemp(suffix=".mp3")
                    tts.save(narration_file)
                    narration_clips.append(AudioFileClip(narration_file))
                spoken_seconds += 1

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()

    final_out = tempfile.mktemp(suffix=".mp4")
    try:
        video_clip = VideoFileClip(temp_out)
        if narration_clips:
            narration_audio = concatenate_audioclips(narration_clips)
            final = video_clip.set_audio(narration_audio)
        else:
            final = video_clip
        final.write_videofile(final_out, codec="libx264", audio_codec="aac", verbose=False, logger=None)
    except Exception as e:
        print("Audio merge failed:", e)
        return temp_out, detections_summary, temp_out

    return final_out, detections_summary, final_out


# ---------------- Login Validation ----------------
def login(username, password):
    if username == "admin" and password == "1234":
        return "✅ Login successful! Welcome to the AI Assistive Mobility Tool."
    else:
        return "❌ Invalid credentials. Try again."


# ---------------- Gradio UI ----------------
with gr.Blocks(
    title="AI Assistive Mobility Tool",
    css="""
    body {
        font-family: 'Poppins', sans-serif;
        background: #fef6e4;   /* light skin color */
        color: #333;
    }
    h1, h2, h3 {color: #222; font-weight: 700;}
    .gradio-container {
        max-width: 1100px;
        margin: auto;
        padding: 20px;
        background: #fffaf2;
        border-radius: 15px;
        box-shadow: 0px 4px 20px rgba(0,0,0,0.08);
    }
    button {
        background: linear-gradient(90deg, #ff9966, #ff5e62) !important;
        color: white !important;
        font-weight: bold !important;
        border-radius: 8px !important;
        padding: 10px 20px !important;
    }
    .card {
        background: #fff3e6;
        border-radius: 12px;
        padding: 20px;
        margin: 10px;
        text-align: center;
        box-shadow: 0px 2px 8px rgba(0,0,0,0.05);
    }
    """
) as demo:
    # Header
    with gr.Row():
        with gr.Column(scale=1):
            gr.Image(value="AI_logo.png", show_label=False, height=80)
        with gr.Column(scale=4):
            gr.Markdown("<h1>Welcome to AI-Powered Assistive Mobility Tool</h1><p>Navigate safely and independently with AI-driven vision assistance.</p>")

    with gr.Tabs():
        with gr.TabItem("🔑 Login"):
            gr.Markdown("### Please login to continue")
            username = gr.Textbox(label="Username")
            password = gr.Textbox(label="Password", type="password")
            login_btn = gr.Button("Login")
            login_output = gr.Label()
            login_btn.click(fn=login, inputs=[username, password], outputs=login_output)

        with gr.TabItem("🏠 Dashboard"):
            gr.Markdown("## Powerful Features for Independent Navigation")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("<div class='card'>🚶 <b>Smart Navigation</b><br>AI-powered route guidance and obstacle detection.</div>")
                with gr.Column():
                    gr.Markdown("<div class='card'>👁️ <b>Scene Recognition</b><br>Real-time object detection and scene awareness.</div>")
                with gr.Column():
                    gr.Markdown("<div class='card'>🛡️ <b>Safety First</b><br>Alerts for potential hazards and safe paths.</div>")

        with gr.TabItem("🖼️ Image Detection"):
            img_input = gr.Image(label="Upload Image", type="filepath")
            conf_img = gr.Slider(0.0, 1.0, value=0.25, step=0.01, label="Confidence Threshold")
            btn_img = gr.Button("🔍 Analyze Image")
            img_out = gr.Image(label="Annotated Image")
            json_out = gr.JSON(label="Detections JSON")
            btn_img.click(fn=process_image, inputs=[img_input, conf_img], outputs=[img_out, json_out])

        with gr.TabItem("🎥 Video Detection"):
            vid_input = gr.Video(label="Upload Video")
            conf_vid = gr.Slider(0.0, 1.0, value=0.25, step=0.01, label="Confidence Threshold")
            btn_vid = gr.Button("▶️ Analyze Video")
            vid_out = gr.Video(label="Processed Video with Narration")
            vid_json = gr.JSON(label="Detections JSON")
            download_link = gr.File(label="⬇️ Download Processed Video")
            btn_vid.click(fn=process_video, inputs=[vid_input, conf_vid], outputs=[vid_out, vid_json, download_link])

        with gr.TabItem("ℹ️ About"):
            gr.Markdown("""
            ### About This Project  
            - **Theme**: Assistive Mobility for Visually Impaired  
            - **Core**: YOLOv8 + MoviePy + gTTS + Gradio  
            - **Features**: Login, Continuous video narration, real-time detections, full annotated playback.  
            """)


# ---------------- Run ----------------
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=5000, share=False)
