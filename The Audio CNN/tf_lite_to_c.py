import os

TFLITE_FILE = "tiny_cnn_int8.tflite"
HEADER_FILE = "model_data.h"

print(f"1️⃣ Reading {TFLITE_FILE}...")
with open(TFLITE_FILE, "rb") as f:
    tflite_data = f.read()

print(f"2️⃣ Generating C++ header file...")
with open(HEADER_FILE, "w") as f:
    f.write("// Auto-generated TensorFlow Lite INT8 Model\n\n")
    f.write("#ifndef MODEL_DATA_H\n")
    f.write("#define MODEL_DATA_H\n\n")
    f.write(f"const unsigned int model_data_len = {len(tflite_data)};\n")
    f.write("const unsigned char model_data[] = {\n  ")
    
    for i, byte in enumerate(tflite_data):
        f.write(f"0x{byte:02x}, ")
        # Add a newline every 12 bytes to make the code readable
        if (i + 1) % 12 == 0:
            f.write("\n  ")
            
    f.write("\n};\n\n")
    f.write("#endif // MODEL_DATA_H\n")

print(f"✅ SUCCESS! Your AI brain is now raw C++ code: {HEADER_FILE}")