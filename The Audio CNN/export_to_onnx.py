import torch
import torch.nn as nn

# ==========================================
# 1. PASTE YOUR EXACT 4-CLASS TINY CNN HERE
# ==========================================
class TinyCNN(nn.Module):
    def __init__(self,input_shape,hidden_units,output_shape):
     super().__init__()
     self.conv_block_1=nn.Sequential(
        nn.Conv2d(in_channels=input_shape,
                  out_channels=hidden_units,
                  kernel_size=3,
                  stride=1,
                  padding=1),
        nn.ReLU(),
        nn.Conv2d(in_channels=hidden_units,
                  out_channels=hidden_units,
                  kernel_size=3,
                  stride=1,
                  padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2)

      )
     self.conv_block_2=nn.Sequential(
        nn.Conv2d(in_channels=hidden_units,
                  out_channels=hidden_units,
                  kernel_size=3,
                  stride=1,
                  padding=1),
        nn.ReLU(),
        nn.Conv2d(in_channels=hidden_units,
                  out_channels=hidden_units,
                  kernel_size=3,
                  stride=1,
                  padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2)
    )
     self.classifier=nn.Sequential(nn.Flatten(),
                                  nn.Linear(in_features=hidden_units*256,
                                            out_features=output_shape))
    def forward(self,x):
     x=self.conv_block_1(x)
     x=self.conv_block_2(x)
    #  print(x.shape)
     x=self.classifier(x)
    #  print(x.shape)
     return x
    # (Paste your architecture here so it matches the weights)

# ==========================================
# 2. LOAD THE MODEL
# ==========================================
print("Loading model weights...")
model = TinyCNN(1,15,4)
model.load_state_dict(torch.load("tiny_cnn_weights.pth", weights_only=True))
model.eval() # MUST be in eval mode for export!

# ==========================================
# 3. CREATE DUMMY INPUT & EXPORT
# ==========================================
# This represents a single 1-channel 64x64 spectrogram image
dummy_input = torch.randn(1, 1, 64, 64)

print("Exporting to ONNX format...")
torch.onnx.export(
    model,                       # The loaded model
    dummy_input,                 # The dummy tensor to trace
    "tiny_cnn.onnx",             # The output filename
    export_params=True,          # Store the trained weights
    opset_version=18,            # A stable ONNX version for TinyML
    do_constant_folding=True,    # Optimizes the model for speed
    input_names=['input'],       # Name of the input layer
    output_names=['output']      # Name of the output layer
)

print("\n✅ Success! Your model is now saved as 'tiny_cnn.onnx'")