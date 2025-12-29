

from ultralytics import YOLO
imort gradio as gr
from PIL import Image

model = YOLO("football-player-detection-model.pt")

def detect(image):
  pre=model.predict(image)
  return Image.fromarray(pre[0].plot())


app = gr.Interface(fn=detect,inputs=gr.Image(type='pil'),outputs=gr.Image(type='pil'),title="football players detection")  

app.launch()

