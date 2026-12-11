import os
import streamlit as st
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms.functional as F
from torchvision.models.detection import ssd300_vgg16
from PIL import Image, ImageDraw, ImageFont

st.set_page_config(page_title="Deteksi Penyakit Daun Tomat (CNN)", layout="wide")

BOX_COLORS = ["#E63946", "#2A9D8F", "#E9C46A", "#F4A261", "#457B9D", "#8338EC"]

@st.cache_resource
def load_trained_model(model_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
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

def get_cnn_summary(model: nn.Module):
    """Mengambil statistik arsitektur dan jumlah layer Conv2d pada model CNN."""
    total_params = sum(p.numel() for p in model.parameters())
    conv_layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    return {
        "Arsitektur": "SSD300 + VGG16 Backbone (CNN)",
        "Ukuran Input": "300 x 300 piksel (RGB)",
        "Jumlah Layer Conv2d": len(conv_layers),
        "Total Parameter": f"{total_params:,}"
    }

def extract_cnn_feature_maps(model: nn.Module, img_tensor: torch.Tensor, layer_idx: int = 0, max_maps: int = 8):
    """Mengekstrak feature map (hasil filter konvolusi) dari backbone VGG16."""
    activations = {}

    def hook_fn(module, input, output):
        activations["feat"] = output.detach().cpu()

    # Mengambil layer konvolusi dari backbone VGG16
    target_layer = model.backbone.features[layer_idx]
    handle = target_layer.register_forward_hook(hook_fn)

    with torch.no_grad():
        predictions = model([img_tensor])[0]

    handle.remove()

    fmap_tensor = activations["feat"][0]  # Shape: [Channel, H, W]
    num_channels = min(max_maps, fmap_tensor.shape[0])
    feature_images = []

    for c in range(num_channels):
        channel_data = fmap_tensor[c]
        c_min, c_max = channel_data.min(), channel_data.max()
        if (c_max - c_min) > 1e-6:
            norm_map = (channel_data - c_min) / (c_max - c_min)
        else:
            norm_map = torch.zeros_like(channel_data)
        pil_map = F.to_pil_image(norm_map).resize((150, 150), Image.Resampling.NEAREST)
        feature_images.append((f"Filter #{c + 1}", pil_map))

    return predictions, feature_images, fmap_tensor.shape

def run_inference(image: Image.Image, model, idx_to_class: dict, device, conf_threshold: float, layer_idx: int):
    img_rgb = image.convert("RGB")
    img_tensor = F.to_tensor(img_rgb).to(device)

    predictions, feature_images, fmap_shape = extract_cnn_feature_maps(
        model, img_tensor, layer_idx=layer_idx, max_maps=8
    )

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

    return annotated_img, detections, feature_images, fmap_shape

# --- SIDEBAR ---
with st.sidebar:
    st.header("Konfigurasi Model CNN")
    model_file = st.text_input("File Model", value="model_tomato_vgg16_100epoch.pth")
    conf_threshold = st.slider("Confidence Threshold", 0.10, 0.95, 0.40, 0.05)

    st.divider()
    st.subheader("Pengaturan Visualisasi CNN")
    cnn_layer_options = {
        "Conv1_1 (Layer 0 - Deteksi Tepi & Warna Awal)": 0,
        "Conv2_1 (Layer 5 - Pola Tekstur Dasar)": 5,
        "Conv3_1 (Layer 10 - Pola Bercak Daun)": 10,
        "Conv4_1 (Layer 17 - Fitur Kompleks)": 17,
    }
    selected_layer_name = st.selectbox("Pilih Layer Konvolusi VGG16", list(cnn_layer_options.keys()))
    selected_layer_idx = cnn_layer_options[selected_layer_name]

    auto_save = st.checkbox("Otomatis simpan ke hasil_testing/", value=False)

    if os.path.exists(model_file):
        model, idx_to_class, device = load_trained_model(model_file)
        st.success(f"Model aktif ({str(device).upper()})")
    else:
        st.error(f"File `{model_file}` tidak ditemukan di folder ini.")
        st.stop()

# --- HALAMAN UTAMA ---
st.title("Deteksi Penyakit Daun Tomat")
st.caption("Implementasi Deep Learning Convolutional Neural Network (SSD300 - VGG16)")

# Komponen Ringkasan Arsitektur CNN
with st.expander("Lihat Detail Arsitektur & Spesifikasi CNN (VGG16 + SSD300)", expanded=False):
    summary = get_cnn_summary(model)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Backbone CNN", "VGG16")
    c2.metric("Total Layer Conv2d", f"{summary['Jumlah Layer Conv2d']} Layer")
    c3.metric("Total Parameter", summary["Total Parameter"])
    c4.metric("Jumlah Kelas", f"{len(idx_to_class)} Kelas")
    st.write("**Daftar Kelas Terlatih:**", ", ".join(idx_to_class.values()))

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
        result_image, detections, feature_images, fmap_shape = run_inference(
            input_image, model, idx_to_class, device, conf_threshold, selected_layer_idx
        )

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

        # Komponen Visualisasi Feature Map CNN
        with st.expander(f"Visualisasi Feature Map CNN — {selected_layer_name} (Dimensi Tensor: {tuple(fmap_shape)})", expanded=True):
            st.caption("Representasi 8 filter pertama hasil ekstraksi fitur konvolusi CNN sebelum masuk ke tahap klasifikasi & bounding box.")
            fmap_cols = st.columns(8)
            for col, (filter_label, fmap_img) in zip(fmap_cols, feature_images):
                with col:
                    st.image(fmap_img, caption=filter_label, use_container_width=True)