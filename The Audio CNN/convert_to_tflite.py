import onnx2tf
import numpy as np
import glob
from PIL import Image
import onnx

ONNX_FILE = "tiny_cnn.onnx"
TF_MODEL_DIR = "saved_model"
CALIB_FILE = "calib_data.npz"
DATASET_DIR = "dataset/train"

# ==========================================
# 🔥 THE FIX: AUTO-DETECT THE TRUE PIPE NAME
# ==========================================
print("🔍 Inspecting ONNX file to find the true input name...")
onnx_model = onnx.load(ONNX_FILE)
true_input_name = onnx_model.graph.input[0].name
print(f"🎯 The PyTorch input pipe is actually named: '{true_input_name}'")

# ==========================================
# 1. SCRAPE REAL IMAGES
# ==========================================
print("\n1️⃣ Scraping Real Images for INT8 Calibration...")
image_paths = glob.glob(f"{DATASET_DIR}/*/*.png")

if len(image_paths) == 0:
    print("❌ ERROR: Could not find any .png files!")
    exit()

np.random.shuffle(image_paths)
num_samples = min(100, len(image_paths))

calib_images = []
for img_path in image_paths[:num_samples]:
    img = Image.open(img_path).convert('L')
    img_array = np.array(img, dtype=np.float32) / 255.0
    calib_images.append(img_array)

calib_data = np.stack(calib_images).reshape(num_samples, 1, 64, 64)

# 🔥 CRITICAL FIX: Save the data using the exact true name as the dictionary key!
# If this key doesn't match the pipe name, the converter ignores it.
kwargs = {true_input_name: calib_data}
np.savez(CALIB_FILE, **kwargs)
print(f"✅ Saved {num_samples} images under the strict key: '{true_input_name}'")

# ==========================================
# 2. CONVERT
# ==========================================
print("\n2️⃣ Converting and Quantizing to INT8 directly via onnx2tf...")
onnx2tf.convert(
    input_onnx_file_path=ONNX_FILE,
    output_folder_path=TF_MODEL_DIR,
    output_integer_quantized_tflite=True,
    quant_type="per-tensor",
    # 🔥 CRITICAL FIX: Tell the converter the exact name to look for!
    custom_input_op_name_np_data_path=[[true_input_name, CALIB_FILE]],
    non_verbose=True
)

print("\n✅ SUCCESS! Check saved_model for tiny_cnn_full_integer_quant.tflite")