import matplotlib
matplotlib.use('Agg')   # ✅ GUI disable (server safe)
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from flask import Flask, render_template, request
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import os
import matplotlib.pyplot as plt
import cv2

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ================= DEVICE =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= MODEL =================
model = models.resnet18(pretrained=False)
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.fc.in_features, 2)
)

model.load_state_dict(torch.load("oral_cancer_model.pth", map_location=device, weights_only=True))
model.to(device)
model.eval()

classes = ['cancer', 'non_cancer']

# ================= TRANSFORM =================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# ================= GRAD-CAM =================
def gradcam(image):
    img = transform(image).unsqueeze(0).to(device)

    gradients = []
    activations = []

    def forward_hook(module, inp, out):
        activations.append(out)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    target_layer = model.layer4[-1]
    target_layer.register_forward_hook(forward_hook)
    target_layer.register_backward_hook(backward_hook)

    output = model(img)
    pred_class = output.argmax()

    model.zero_grad()
    output[0, pred_class].backward()

    grads = gradients[0].cpu().data.numpy()[0]
    acts = activations[0].cpu().data.numpy()[0]

    weights = np.mean(grads, axis=(1, 2))
    cam = np.zeros(acts.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * acts[i]

    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (224, 224))
    cam = cam / cam.max()

    img_np = np.array(image.resize((224,224))) / 255.0
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    overlay = heatmap * 0.4 + img_np * 255

    return overlay.astype(np.uint8)

# ================= ROUTES =================
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files['file']
        
        if file:
            path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(path)

            image = Image.open(path)

            # Prediction
            img_tensor = transform(image).unsqueeze(0).to(device)
            with torch.no_grad():
                outputs = model(img_tensor)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

            prediction = classes[np.argmax(probs)]
            confidence = float(np.max(probs) * 100)

            # Graph save
            plt.figure()
            plt.bar(classes, probs)
            plt.title("Confidence")
            graph_path = os.path.join(UPLOAD_FOLDER, "graph.png")
            plt.savefig(graph_path)
            plt.close()

            # Grad-CAM save
            cam_image = gradcam(image)
            cam_path = os.path.join(UPLOAD_FOLDER, "cam.png")
            cv2.imwrite(cam_path, cam_image)

            return render_template('index.html',
                                   prediction=prediction,
                                   confidence=confidence,
                                   image=path,
                                   graph=graph_path,
                                   cam=cam_path)

    return render_template('index.html')

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)