import joblib
import gradio as gr
model=joblib.load("/content/model.pk1")
cv=joblib.load("/content/cv.pk1")
def predict(headline):
  q=cv.transform([headline])
  pred=model.predict(q)[0]
  return pred
iface=gr.Interface(fn=predict,inputs="text",outputs="text")
iface.launch(server_name="0.0.0.0")
