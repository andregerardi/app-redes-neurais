import streamlit as st
from PIL import Image, ImageOps, ImageFilter, ImageEnhance
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import torch

# --- Configuração da página ---
st.set_page_config(page_title="Reconhecimento de Caracteres com Redes Neurais", layout="centered")
st.title("📷 Reconhecimento de Texto com Redes Neurais")

st.markdown(
    """
    Este aplicativo utiliza TrOCR. Para manuscrito, use o modelo handwriten e aplique pré-processamento.
    """
)

# --- Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Carregar modelo e processador ---
@st.cache_resource
def load_model():
    model_name = "microsoft/trocr-base-printed"  # modelo para manuscritos
    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name)
    model.to(device)
    model.eval()
    return processor, model

processor, model = load_model()

# --- Função de pré-processamento da imagem ---
def enhance_image(pil_img: Image.Image) -> Image.Image:
    # converte para RGB (garante 3 canais), depois aplica ajustes simples
    img = pil_img.convert("RGB")
    img = ImageOps.grayscale(img)               # opcional: trabalhar em tons de cinza
    img = ImageEnhance.Contrast(img).enhance(1.8)
    img = img.filter(ImageFilter.SHARPEN)
    # opcional: binarizar para reduzir ruído (ajuste o threshold conforme necessário)
    img = img.point(lambda p: 255 if p > 130 else 0)
    return img.convert("RGB")

# --- Upload ou captura de imagem ---
uploaded_file = st.file_uploader("Envie uma imagem ou tire uma foto", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Original", use_column_width=True)

    img_proc = enhance_image(image)
    st.image(img_proc, caption="Pré-processada", use_column_width=True)

    with st.spinner("🔍 Reconhecendo texto..."):
        # Pré-processar imagem pelo processor (ajusta tamanho/normalização)
        pixel_values = processor(images=img_proc, return_tensors="pt").pixel_values.to(device)

        # Geração de texto com beam search e parâmetros ajustáveis
        with torch.no_grad():
            generated_ids = model.generate(
                pixel_values,
                num_beams=5,
                max_length=256,
                early_stopping=True,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
            )
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    st.success("✅ Texto reconhecido:")
    st.markdown(f"### 🧾 {generated_text}")
    st.text_area("Edite o texto reconhecido se desejar:", generated_text, height=150)
else:
    st.info("📸 Insira uma imagem para começar.")

st.markdown("---")
st.caption("App desenvolvido como experimento — Disciplina Introdução a Ciência Cognitiva.")
