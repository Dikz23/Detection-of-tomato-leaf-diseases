import os
import streamlit as st
import torch
import torchvision
import torchvision.transforms.functional as F
from torchvision.models.detection import ssd300_vgg16
from PIL import Image, ImageDraw, ImageFont

st.set_page_config(page_title="Deteksi Penyakit Daun Tomat", layout="wide")

BOX_COLORS = ["#E63946", "#2A9D8F", "#E9C46A", "#F4A261", "#457B9D", "#8338EC"]

@st.cache_resource
def load_trained_model(model_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    class_to_idx = checkpoint["class_to_idx"]
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    num_classes = len(class_to_idx) + 1

    model = ssd300_vgg16(weights=None, weights_backbone=None)
    in_channels = [512, 1024, 512, 256, 256, 256]
    num_anchors = model.anchor_generator.num_anchors_per_location()
    model.head.classification_head = torchvision.models.detection.ssd.SSDClassificationHead(
        in_channels, num_anchors, num_classes
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, idx_to_class, device

def run_inference(image: Image.Image, model, idx_to_class: dict, device, conf_threshold: float):
    img_rgb = image.convert("RGB")
    img_tensor = F.to_tensor(img_rgb).to(device)

    with torch.no_grad():
        predictions = model([img_tensor])[0]

    annotated_img = img_rgb.copy()
    draw = ImageDraw.Draw(annotated_img)
    width, height = annotated_img.size
    line_width = max(2, int(min(width, height) * 0.006))
    font_size = max(14, int(min(width, height) * 0.028))

    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except IOError:
        font = ImageFont.load_default()

    detections = []
    for box, label, score in zip(predictions["boxes"], predictions["labels"], predictions["scores"]):
        score_val = score.item()
        if score_val >= conf_threshold:
            xmin, ymin, xmax, ymax = box.tolist()
            label_id = label.item()
            cls_name = idx_to_class.get(label_id, f"Class-{label_id}")
            color = BOX_COLORS[(label_id - 1) % len(BOX_COLORS)]

            draw.rectangle([xmin, ymin, xmax, ymax], outline=color, width=line_width)
            caption = f"{cls_name} {score_val * 100:.1f}%"
            text_bbox = draw.textbbox((xmin, ymin), caption, font=font)
            text_w = text_bbox[2] - text_bbox[0] + 8
            text_h = text_bbox[3] - text_bbox[1] + 6

            label_ymin = max(0, ymin - text_h)
            draw.rectangle([xmin, label_ymin, xmin + text_w, label_ymin + text_h], fill=color)
            draw.text((xmin + 4, label_ymin + 2), caption, fill="white", font=font)

            detections.append({
                "Penyakit / Kelas": cls_name,
                "Confidence (%)": round(score_val * 100, 2),
                "Koordinat Box": f"[{int(xmin)}, {int(ymin)}, {int(xmax)}, {int(ymax)}]"
            })

    return annotated_img, detections

with st.sidebar:
    st.header("Konfigurasi Model")
    model_file = st.text_input("File Model", value="model_tomato_vgg16_100epoch.pth")
    conf_threshold = st.slider("Confidence Threshold", 0.10, 0.95, 0.40, 0.05)
    auto_save = st.checkbox("Otomatis simpan ke hasil_testing/", value=True)

    if os.path.exists(model_file):
        model, idx_to_class, device = load_trained_model(model_file)
        st.success(f"Model aktif ({str(device).upper()})")
    else:
        st.error(f"File `{model_file}` tidak ditemukan di folder ini.")
        st.stop()

st.title("Deteksi Penyakit Daun Tomat")

uploaded_files = st.file_uploader(
    "Unggah gambar daun tomat (JPG / PNG)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

if uploaded_files:
    os.makedirs("hasil_testing", exist_ok=True)
    for idx, uploaded_file in enumerate(uploaded_files, start=1):
        st.divider()
        st.subheader(f"Pengujian #{idx}: {uploaded_file.name}")
        input_image = Image.open(uploaded_file)
        result_image, detections = run_inference(input_image, model, idx_to_class, device, conf_threshold)

        if auto_save:
            base_name = os.path.splitext(uploaded_file.name)[0]
            saved_path = os.path.join("hasil_testing", f"hasil_{base_name}.jpg")
            result_image.save(saved_path, quality=95)

        col1, col2 = st.columns(2)
        with col1:
            st.image(input_image, caption="Gambar Asli", use_container_width=True)
        with col2:
            st.image(result_image, caption="Hasil Deteksi", use_container_width=True)

        if detections:
            st.dataframe(detections, use_container_width=True, hide_index=True)
        else:
            st.warning("Tidak ada objek terdeteksi di atas threshold.")